#pragma once

#include <juce_audio_processors/juce_audio_processors.h>
#include <RTNeural/RTNeural.h>
#include <vector>
#include <memory>
#include <cmath>

/**
 * C++ inference engine pro HybridAmpModel (L-NL-L architektura).
 *
 * Architektura:
 *   L1: CausalConv1D(1→1, k=15)
 *   NL: N × TCNBlock (CausalConv1D + FiLM + Snake + residual + global skip)
 *   Output: Conv1D(H→H,k=1) → Snake → Conv1D(H→1,k=1)
 *
 * Kondicionování: FiLM vrstva v každém TCN bloku reaguje na gain parametr (0.0–1.0).
 * Zpracování: sample-by-sample (RTNeural udržuje vnitřní stav delay line).
 */
class HybridAmpModel
{
public:
    HybridAmpModel() = default;
    ~HybridAmpModel() = default;

    HybridAmpModel (HybridAmpModel&&) = default;
    HybridAmpModel& operator= (HybridAmpModel&&) = default;

    /** Načte váhy z JUCE JSON. Vrátí false při chybě. */
    bool loadFromJson (const juce::var& json);

    /** Předpočítá FiLM gamma/beta pro všechny bloky. Volat jednou per-buffer. */
    void setGain (float gainParam) noexcept;

    /** Zpracuje jeden sample. Před prvním voláním je třeba zavolat setGain(). */
    float forward (float input) noexcept;

    /** Resetuje vnitřní stav všech konvolucí (při startu/změně modelu). */
    void reset();

    bool isLoaded() const noexcept { return loaded; }
    int  getNumLayers() const noexcept { return (int) blocks.size(); }

private:
    // --- Pomocné matematické funkce ---

    static inline float flushDenormals (float x) noexcept
    {
        return (std::abs (x) < 1e-15f) ? 0.0f : x;
    }

    static inline float snakeFn (float x, float alpha) noexcept
    {
        float s = std::sin (alpha * x);
        return x + (s * s) / std::max (alpha, 0.01f);
    }

    static inline float geluFn (float x) noexcept
    {
        constexpr float k = 0.7978845608f; // sqrt(2/pi)
        return 0.5f * x * (1.0f + std::tanh (k * (x + 0.044715f * x * x * x)));
    }

    // --- JSON parsování ---
    static std::vector<std::vector<std::vector<float>>> parse3D (const juce::var& arr);
    static std::vector<std::vector<float>>              parse2D (const juce::var& arr);
    static std::vector<float>                           parse1D (const juce::var& arr);

    // --- TCN blok ---
    struct TCNBlock
    {
        std::unique_ptr<RTNeural::Conv1D<float>> mainConv;
        std::unique_ptr<RTNeural::Conv1D<float>> resConv;   // nullptr = Identity

        std::vector<float> snakeAlpha;  // [out_ch]
        std::vector<float> filmWeight;  // [2*out_ch]  (MLP weight, cond_dim=1)
        std::vector<float> filmBias;    // [2*out_ch]

        int inCh  = 0;
        int outCh = 0;

        // FiLM předpočítané per-buffer (setGain())
        std::vector<float> filmGamma; // [out_ch]
        std::vector<float> filmBeta;  // [out_ch]

        // Pracovní buffery (alokované jednou při načítání)
        std::vector<float> convBuf;   // po conv + FiLM (= skip)
        std::vector<float> resBuf;    // residual
        std::vector<float> actBuf;    // po snake (výstup bloku)

        TCNBlock() = default;
        TCNBlock (TCNBlock&&) = default;
        TCNBlock& operator= (TCNBlock&&) = default;
    };

    // --- Vrstvy modelu ---
    std::unique_ptr<RTNeural::Conv1D<float>> l1Conv;   // 1→1, k=15

    std::vector<TCNBlock> blocks;

    std::unique_ptr<RTNeural::Conv1D<float>> outConv1;  // H→H, k=1
    std::unique_ptr<RTNeural::Conv1D<float>> outConv2;  // H→1, k=1
    std::vector<float> outSnakeAlpha;                   // [hidden_ch]

    // --- Pracovní buffery ---
    std::vector<float> l1Buf;       // [1]
    std::vector<float> skipSum;     // [hidden_ch]
    std::vector<float> outMidBuf;   // [hidden_ch]

    int hiddenCh = 32;
    bool loaded  = false;

    JUCE_DECLARE_NON_COPYABLE (HybridAmpModel)
};
