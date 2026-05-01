#pragma once

#include <juce_audio_processors/juce_audio_processors.h>
#include "HybridAmpModel.h"
#include <atomic>

class BlackstarMiniTCNProcessor : public juce::AudioProcessor
{
public:
    BlackstarMiniTCNProcessor();
    ~BlackstarMiniTCNProcessor() override = default;

    // --- Audio lifecycle ---
    void prepareToPlay (double sampleRate, int samplesPerBlock) override;
    void releaseResources() override {}
    void processBlock (juce::AudioBuffer<float>&, juce::MidiBuffer&) override;

    // --- Editor ---
    juce::AudioProcessorEditor* createEditor() override;
    bool hasEditor() const override { return true; }

    // --- Metadata ---
    const juce::String getName() const override { return JucePlugin_Name; }
    bool acceptsMidi() const override { return false; }
    bool producesMidi() const override { return false; }
    double getTailLengthSeconds() const override { return 0.0; }

    // --- Programs ---
    int getNumPrograms() override { return 1; }
    int getCurrentProgram() override { return 0; }
    void setCurrentProgram (int) override {}
    const juce::String getProgramName (int) override { return {}; }
    void changeProgramName (int, const juce::String&) override {}

    // --- State persistence ---
    void getStateInformation (juce::MemoryBlock& destData) override;
    void setStateInformation (const void* data, int sizeInBytes) override;

    // Přístup z editoru
    juce::AudioProcessorValueTreeState& getAPVTS() { return apvts; }
    double getProcessingTimeMs() const noexcept { return processingTimeMs.load(); }

private:
    HybridAmpModel model;
    std::atomic<double> processingTimeMs { 0.0 };

    juce::AudioProcessorValueTreeState apvts;
    static juce::AudioProcessorValueTreeState::ParameterLayout createParameterLayout();

    void loadModel();

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR (BlackstarMiniTCNProcessor)
};
