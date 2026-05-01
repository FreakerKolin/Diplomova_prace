#pragma once

#include <juce_audio_processors/juce_audio_processors.h>
#include "PluginProcessor.h"

class BlackstarMiniTCNEditor : public juce::AudioProcessorEditor,
                               private juce::Timer
{
public:
    explicit BlackstarMiniTCNEditor (BlackstarMiniTCNProcessor&);
    ~BlackstarMiniTCNEditor() override = default;

    void paint (juce::Graphics&) override;
    void resized() override;

private:
    BlackstarMiniTCNProcessor& audioProcessor;

    juce::Slider gainSlider;
    juce::Label  gainLabel;
    std::unique_ptr<juce::AudioProcessorValueTreeState::SliderAttachment> gainAttachment;

    juce::Slider mixSlider;
    juce::Label  mixLabel;
    std::unique_ptr<juce::AudioProcessorValueTreeState::SliderAttachment> mixAttachment;

    juce::Label perfLabel;
    void timerCallback() override;

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR (BlackstarMiniTCNEditor)
};
