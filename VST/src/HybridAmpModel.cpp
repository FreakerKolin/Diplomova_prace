#include "HybridAmpModel.h"

// =============================================================================
// JSON parsování
// =============================================================================

std::vector<float> HybridAmpModel::parse1D (const juce::var& arr)
{
    std::vector<float> result;
    auto* a = arr.getArray();
    if (a == nullptr) return result;
    result.reserve ((size_t) a->size());
    for (auto& v : *a)
        result.push_back ((float) v);
    return result;
}

std::vector<std::vector<float>> HybridAmpModel::parse2D (const juce::var& arr)
{
    std::vector<std::vector<float>> result;
    auto* d0 = arr.getArray();
    if (d0 == nullptr) return result;
    result.reserve ((size_t) d0->size());
    for (auto& v0 : *d0)
        result.push_back (parse1D (v0));
    return result;
}

std::vector<std::vector<std::vector<float>>> HybridAmpModel::parse3D (const juce::var& arr)
{
    std::vector<std::vector<std::vector<float>>> result;
    auto* d0 = arr.getArray();
    if (d0 == nullptr) return result;
    result.reserve ((size_t) d0->size());
    for (auto& v0 : *d0)
        result.push_back (parse2D (v0));
    return result;
}

// =============================================================================
// Načítání modelu
// =============================================================================

bool HybridAmpModel::loadFromJson (const juce::var& json)
{
    loaded = false;
    blocks.clear();

    auto* root = json.getDynamicObject();
    if (root == nullptr)
    {
        DBG ("HybridAmpModel: JSON neni objekt!");
        return false;
    }

    // --- Metadata ---
    auto meta = root->getProperty ("metadata");
    hiddenCh     = (int) meta.getProperty ("hidden_ch", 32);
    int numLayers   = (int) meta.getProperty ("num_layers", 7);
    int kernelSize  = (int) meta.getProperty ("kernel_size", 5);
    int l1KernelSz  = (int) meta.getProperty ("l1_kernel_size", 15);

    DBG ("Nacitam model: " << numLayers << "L, hidden=" << hiddenCh << ", k=" << kernelSize);

    // --- L1 pre-filter (1→1, k=l1KernelSz, d=1) ---
    {
        auto l1Data = root->getProperty ("l1_filter");
        auto w3d = parse3D (l1Data.getProperty ("weight", {}));
        if (w3d.empty())
        {
            DBG ("HybridAmpModel: chybi l1_filter.weight!");
            return false;
        }
        l1Conv = std::make_unique<RTNeural::Conv1D<float>> (1, 1, l1KernelSz, 1);
        l1Conv->setWeights (w3d);
        l1Conv->setBias (std::vector<float> (1, 0.0f));   // L1 nema bias
    }
    l1Buf.assign (1, 0.0f);

    // --- TCN bloky ---
    auto tcnBlocksVar = root->getProperty ("tcn_blocks");
    auto* tcnArr = tcnBlocksVar.getArray();
    if (tcnArr == nullptr || tcnArr->size() != numLayers)
    {
        DBG ("HybridAmpModel: spatny pocet TCN bloku!");
        return false;
    }

    blocks.reserve ((size_t) numLayers);
    for (int i = 0; i < numLayers; ++i)
    {
        auto blockVar = (*tcnArr)[(int) i];
        TCNBlock block;

        int dilation = (int) blockVar.getProperty ("dilation", 1);
        int inCh  = (i == 0) ? 1 : hiddenCh;
        int outCh = hiddenCh;
        block.inCh  = inCh;
        block.outCh = outCh;

        // Main conv (baked weight_norm)
        {
            auto convData = blockVar.getProperty ("conv", {});
            auto w3d = parse3D (convData.getProperty ("weight", {}));
            auto bias = parse1D (convData.getProperty ("bias", {}));
            if (w3d.empty() || bias.empty())
            {
                DBG ("HybridAmpModel: chybi conv vahy pro blok " << i);
                return false;
            }
            block.mainConv = std::make_unique<RTNeural::Conv1D<float>> (inCh, outCh, kernelSize, dilation);
            block.mainConv->setWeights (w3d);
            block.mainConv->setBias (bias);
        }

        // FiLM (Linear(1 → 2*outCh) + GELU)
        {
            auto filmData = blockVar.getProperty ("film", {});
            auto w2d = parse2D (filmData.getProperty ("linear_weight", {}));
            auto filmBias = parse1D (filmData.getProperty ("linear_bias", {}));
            if (w2d.empty() || filmBias.empty())
            {
                DBG ("HybridAmpModel: chybi FiLM vahy pro blok " << i);
                return false;
            }
            // Film weight ma tvar [2*outCh][1] — extrahujeme jako flat [2*outCh]
            block.filmWeight.resize (w2d.size());
            for (int j = 0; j < (int) w2d.size(); ++j)
                block.filmWeight[j] = w2d[j].empty() ? 0.0f : w2d[j][0];
            block.filmBias = std::move (filmBias);
        }

        // Snake alpha [out_ch]
        {
            auto snakeVar = blockVar.getProperty ("snake_alpha", {});
            auto* snakeArr = snakeVar.getArray();
            if (snakeArr != nullptr)
            {
                block.snakeAlpha.reserve ((size_t) snakeArr->size());
                for (auto& v : *snakeArr)
                    block.snakeAlpha.push_back (std::max ((float) v, 0.01f));
            }
            else
            {
                // Scalar alpha (shouldn't happen, but fallback)
                block.snakeAlpha.assign ((size_t) outCh, std::max ((float) snakeVar, 0.01f));
            }
        }

        // Residual conv (pouze blok 0: 1→hiddenCh; ostatní = Identity)
        {
            auto resVar = blockVar.getProperty ("residual_conv", {});
            if (resVar.isObject())
            {
                auto w3d = parse3D (resVar.getProperty ("weight", {}));
                auto bias = parse1D (resVar.getProperty ("bias", {}));
                if (!w3d.empty() && !bias.empty())
                {
                    block.resConv = std::make_unique<RTNeural::Conv1D<float>> (inCh, outCh, 1, 1);
                    block.resConv->setWeights (w3d);
                    block.resConv->setBias (bias);
                }
            }
            // Pokud resVar je null nebo prazdny — Identity (resConv == nullptr)
        }

        // Alokace pracovnich bufferu
        block.filmGamma.assign ((size_t) outCh, 0.0f);
        block.filmBeta.assign  ((size_t) outCh, 0.0f);
        block.convBuf.assign   ((size_t) outCh, 0.0f);
        block.resBuf.assign    ((size_t) outCh, 0.0f);
        block.actBuf.assign    ((size_t) outCh, 0.0f);

        blocks.push_back (std::move (block));
    }

    // --- Output stage ---
    skipSum.assign   ((size_t) hiddenCh, 0.0f);
    outMidBuf.assign ((size_t) hiddenCh, 0.0f);

    {
        auto outStage = root->getProperty ("output_stage");

        // conv1: hidden→hidden, k=1
        auto conv1Data = outStage.getProperty ("conv1", {});
        auto w1 = parse3D (conv1Data.getProperty ("weight", {}));
        auto b1 = parse1D (conv1Data.getProperty ("bias", {}));
        if (w1.empty() || b1.empty()) { DBG ("HybridAmpModel: chybi output_stage.conv1!"); return false; }
        outConv1 = std::make_unique<RTNeural::Conv1D<float>> (hiddenCh, hiddenCh, 1, 1);
        outConv1->setWeights (w1);
        outConv1->setBias (b1);

        // Snake alpha pro output stage
        auto snakeVar = outStage.getProperty ("snake_alpha", {});
        auto* snakeArr = snakeVar.getArray();
        if (snakeArr != nullptr)
        {
            outSnakeAlpha.reserve ((size_t) snakeArr->size());
            for (auto& v : *snakeArr)
                outSnakeAlpha.push_back (std::max ((float) v, 0.01f));
        }
        else
        {
            outSnakeAlpha.assign ((size_t) hiddenCh, std::max ((float) snakeVar, 0.01f));
        }

        // conv2: hidden→1, k=1
        auto conv2Data = outStage.getProperty ("conv2", {});
        auto w2 = parse3D (conv2Data.getProperty ("weight", {}));
        auto b2 = parse1D (conv2Data.getProperty ("bias", {}));
        if (w2.empty() || b2.empty()) { DBG ("HybridAmpModel: chybi output_stage.conv2!"); return false; }
        outConv2 = std::make_unique<RTNeural::Conv1D<float>> (hiddenCh, 1, 1, 1);
        outConv2->setWeights (w2);
        outConv2->setBias (b2);
    }

    reset();
    loaded = true;
    DBG ("HybridAmpModel: model uspesne nacten (" << numLayers << " vrstev).");
    return true;
}

// =============================================================================
// Reset stavu
// =============================================================================

void HybridAmpModel::reset()
{
    if (l1Conv)   l1Conv->reset();
    for (auto& b : blocks)
    {
        if (b.mainConv) b.mainConv->reset();
        if (b.resConv)  b.resConv->reset();
        std::fill (b.convBuf.begin(), b.convBuf.end(), 0.0f);
        std::fill (b.resBuf.begin(),  b.resBuf.end(),  0.0f);
        std::fill (b.actBuf.begin(),  b.actBuf.end(),  0.0f);
    }
    if (outConv1) outConv1->reset();
    if (outConv2) outConv2->reset();
    std::fill (l1Buf.begin(),    l1Buf.end(),    0.0f);
    std::fill (skipSum.begin(),  skipSum.end(),  0.0f);
    std::fill (outMidBuf.begin(), outMidBuf.end(), 0.0f);
}

// =============================================================================
// Předpočítání FiLM — volat jednou per-buffer
// =============================================================================

void HybridAmpModel::setGain (float gainParam) noexcept
{
    const float gain = 0.2f + gainParam * 0.8f;
    for (auto& block : blocks)
    {
        const int N = block.outCh;
        for (int j = 0; j < N; ++j)
        {
            block.filmGamma[j] = geluFn (block.filmWeight[j]       * gain + block.filmBias[j]);
            block.filmBeta[j]  = geluFn (block.filmWeight[j + N]   * gain + block.filmBias[j + N]);
        }
    }
}

// =============================================================================
// Inference — sample-by-sample
// =============================================================================

float HybridAmpModel::forward (float input) noexcept
{
    // --- L1 pre-filter ---
    float l1In[1] = { input };
    l1Conv->forward (l1In, l1Buf.data());

    // --- TCN bloky s global skip connections ---
    std::fill (skipSum.begin(), skipSum.end(), 0.0f);
    const float* cur = l1Buf.data();
    int curCh = 1;

    for (auto& block : blocks)
    {
        // 1. Main conv (kauzální, RTNeural spravuje delay line)
        block.mainConv->forward (cur, block.convBuf.data());

        // 2. FiLM: použij předpočítané gamma/beta (setGain() voláno per-buffer)
        {
            const int N = block.outCh;
            for (int j = 0; j < N; ++j)
            {
                block.convBuf[j] *= (1.0f + block.filmGamma[j]);
                block.convBuf[j] += block.filmBeta[j];
            }
        }

        // 3. Skip = convBuf (post-FiLM, pre-aktivace)
        for (int j = 0; j < block.outCh; ++j)
            skipSum[j] += block.convBuf[j];

        // 4. Residual
        if (block.resConv != nullptr)
            block.resConv->forward (cur, block.resBuf.data());
        else
            std::copy (cur, cur + block.outCh, block.resBuf.data());

        // 5. Snake(conv + res) + denormal flushing
        for (int j = 0; j < block.outCh; ++j)
            block.actBuf[j] = flushDenormals (snakeFn (block.convBuf[j] + block.resBuf[j], block.snakeAlpha[j]));

        cur   = block.actBuf.data();
        curCh = block.outCh;
    }

    // --- Normalizace global skip ---
    const float invSqrt = 1.0f / std::sqrt ((float) blocks.size());
    for (auto& s : skipSum) s *= invSqrt;

    // --- Output stage ---
    outConv1->forward (skipSum.data(), outMidBuf.data());
    for (int j = 0; j < hiddenCh; ++j)
        outMidBuf[j] = flushDenormals (snakeFn (outMidBuf[j], outSnakeAlpha[j]));

    float finalOut[1];
    outConv2->forward (outMidBuf.data(), finalOut);

    return flushDenormals (finalOut[0]);
}
