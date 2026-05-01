#include "PluginProcessor.h"
#include "PluginEditor.h"
#include "BinaryData.h"

// =============================================================================
// Parameter layout
// =============================================================================

juce::AudioProcessorValueTreeState::ParameterLayout
BlackstarMiniTCNProcessor::createParameterLayout()
{
    juce::AudioProcessorValueTreeState::ParameterLayout layout;

    layout.add (std::make_unique<juce::AudioParameterFloat> (
        juce::ParameterID { "gain", 1 },
        "Gain",
        juce::NormalisableRange<float> (0.0f, 1.0f, 0.001f),
        0.5f,
        juce::AudioParameterFloatAttributes().withLabel ("%")
    ));

    layout.add (std::make_unique<juce::AudioParameterFloat> (
        juce::ParameterID { "mix", 1 },
        "Mix",
        juce::NormalisableRange<float> (0.0f, 1.0f, 0.001f),
        1.0f,
        juce::AudioParameterFloatAttributes().withLabel ("%")
    ));

    return layout;
}

// =============================================================================
// Konstruktor
// =============================================================================

BlackstarMiniTCNProcessor::BlackstarMiniTCNProcessor()
    : AudioProcessor (BusesProperties()
          .withInput  ("Input",  juce::AudioChannelSet::mono(), true)
          .withOutput ("Output", juce::AudioChannelSet::mono(), true)),
      apvts (*this, nullptr, "Parameters", createParameterLayout())
{
    loadModel();
}

// =============================================================================
// Načtení modelu z BinaryData
// =============================================================================

void BlackstarMiniTCNProcessor::loadModel()
{
    // Načtení JSON z BinaryData (kompilovaný do binárky)
    juce::String jsonText (BinaryData::model_json,
                           BinaryData::model_jsonSize);

    auto parsed = juce::JSON::parse (jsonText);

    if (! parsed.isObject())
    {
        DBG ("CHYBA: Nelze parsovat model JSON!");
        return;
    }

    const bool ok = model.loadFromJson (parsed);
    DBG (ok ? "Model nacten OK." : "CHYBA: HybridAmpModel::loadFromJson selhal!");
    juce::ignoreUnused (ok);
}

// =============================================================================
// Audio processing
// =============================================================================

void BlackstarMiniTCNProcessor::prepareToPlay (double /*sampleRate*/, int /*samplesPerBlock*/)
{
    model.reset();
}

void BlackstarMiniTCNProcessor::processBlock (juce::AudioBuffer<float>& buffer,
                                               juce::MidiBuffer& /*midiMessages*/)
{
    juce::ScopedNoDenormals noDenormals;

    const int numIn  = getTotalNumInputChannels();
    const int numOut = getTotalNumOutputChannels();

    for (int ch = numIn; ch < numOut; ++ch)
        buffer.clear (ch, 0, buffer.getNumSamples());

    if (! model.isLoaded())
        return;

    const auto t0 = juce::Time::getHighResolutionTicks();

    const float gainParam = apvts.getRawParameterValue ("gain")->load();
    const float mixParam  = apvts.getRawParameterValue ("mix")->load();

    auto* channelData = buffer.getWritePointer (0);
    const int numSamples = buffer.getNumSamples();

    model.setGain (gainParam);   // FiLM předpočítáno jednou pro celý buffer

    for (int i = 0; i < numSamples; ++i)
    {
        const float dry = channelData[i];
        const float wet = model.forward (dry);
        channelData[i] = dry * (1.0f - mixParam) + wet * mixParam;
    }

    // Stereo output: zkopírovat mono do druhého kanálu
    if (numOut > 1)
    {
        auto* right = buffer.getWritePointer (1);
        juce::FloatVectorOperations::copy (right, channelData, numSamples);
    }

    const auto t1 = juce::Time::getHighResolutionTicks();
    processingTimeMs.store (juce::Time::highResolutionTicksToSeconds (t1 - t0) * 1000.0);
}

// =============================================================================
// State persistence (Gain se uloží při uložení projektu v DAW)
// =============================================================================

void BlackstarMiniTCNProcessor::getStateInformation (juce::MemoryBlock& destData)
{
    auto state = apvts.copyState();
    std::unique_ptr<juce::XmlElement> xml (state.createXml());
    copyXmlToBinary (*xml, destData);
}

void BlackstarMiniTCNProcessor::setStateInformation (const void* data, int sizeInBytes)
{
    std::unique_ptr<juce::XmlElement> xml (getXmlFromBinary (data, sizeInBytes));
    if (xml != nullptr && xml->hasTagName (apvts.state.getType()))
        apvts.replaceState (juce::ValueTree::fromXml (*xml));
}

// =============================================================================
// JUCE plugin entry point
// =============================================================================

juce::AudioProcessorEditor* BlackstarMiniTCNProcessor::createEditor()
{
    return new BlackstarMiniTCNEditor (*this);
}

juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter()
{
    return new BlackstarMiniTCNProcessor();
}
