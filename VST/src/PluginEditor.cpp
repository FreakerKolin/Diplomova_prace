#include "PluginEditor.h"

// --- Amp-panel colour palette ---
static const juce::Colour bgTop        { 0xff2a2a2a };
static const juce::Colour bgBottom     { 0xff0d0d0d };
static const juce::Colour headerLeft   { 0xff3a3a3a };
static const juce::Colour headerMid    { 0xff555555 };
static const juce::Colour accentColour { 0xff4fc3f7 };
static const juce::Colour knobColour   { 0xffe94560 };
static const juce::Colour screwColour  { 0xff888888 };
static const juce::Colour screwDark    { 0xff444444 };

BlackstarMiniTCNEditor::BlackstarMiniTCNEditor (BlackstarMiniTCNProcessor& p)
    : AudioProcessorEditor (&p), audioProcessor (p)
{
    setSize (420, 280);

    // --- Gain slider (rotary knob) ---
    gainSlider.setSliderStyle (juce::Slider::RotaryVerticalDrag);
    gainSlider.setTextBoxStyle (juce::Slider::TextBoxBelow, false, 60, 20);
    gainSlider.setColour (juce::Slider::rotarySliderFillColourId,  knobColour);
    gainSlider.setColour (juce::Slider::rotarySliderOutlineColourId, juce::Colour (0xff333333));
    gainSlider.setColour (juce::Slider::thumbColourId, juce::Colours::white);
    gainSlider.setColour (juce::Slider::textBoxTextColourId, juce::Colours::lightgrey);
    gainSlider.setColour (juce::Slider::textBoxOutlineColourId, juce::Colours::transparentBlack);
    addAndMakeVisible (gainSlider);

    gainAttachment = std::make_unique<juce::AudioProcessorValueTreeState::SliderAttachment> (
        audioProcessor.getAPVTS(), "gain", gainSlider);

    // --- Gain label ---
    gainLabel.setText ("GAIN", juce::dontSendNotification);
    gainLabel.setFont (juce::FontOptions (13.0f, juce::Font::bold));
    gainLabel.setColour (juce::Label::textColourId, knobColour);
    gainLabel.setJustificationType (juce::Justification::centred);
    addAndMakeVisible (gainLabel);

    // --- Mix slider (dry/wet) ---
    mixSlider.setSliderStyle (juce::Slider::RotaryVerticalDrag);
    mixSlider.setTextBoxStyle (juce::Slider::TextBoxBelow, false, 60, 20);
    mixSlider.setColour (juce::Slider::rotarySliderFillColourId,  accentColour);
    mixSlider.setColour (juce::Slider::rotarySliderOutlineColourId, juce::Colour (0xff333333));
    mixSlider.setColour (juce::Slider::thumbColourId, juce::Colours::white);
    mixSlider.setColour (juce::Slider::textBoxTextColourId, juce::Colours::lightgrey);
    mixSlider.setColour (juce::Slider::textBoxOutlineColourId, juce::Colours::transparentBlack);
    addAndMakeVisible (mixSlider);

    mixAttachment = std::make_unique<juce::AudioProcessorValueTreeState::SliderAttachment> (
        audioProcessor.getAPVTS(), "mix", mixSlider);

    // --- Mix label ---
    mixLabel.setText ("MIX", juce::dontSendNotification);
    mixLabel.setFont (juce::FontOptions (13.0f, juce::Font::bold));
    mixLabel.setColour (juce::Label::textColourId, accentColour);
    mixLabel.setJustificationType (juce::Justification::centred);
    addAndMakeVisible (mixLabel);

    // --- DSP performance label ---
    perfLabel.setFont (juce::FontOptions (10.0f));
    perfLabel.setColour (juce::Label::textColourId, juce::Colour (0xff6a9fca));
    perfLabel.setJustificationType (juce::Justification::centred);
    addAndMakeVisible (perfLabel);
    startTimerHz (10);
}

void BlackstarMiniTCNEditor::paint (juce::Graphics& g)
{
    const float w = (float) getWidth();
    const float h = (float) getHeight();

    // === Background gradient (tolex-style dark amp panel) ===
    g.setGradientFill (juce::ColourGradient (bgTop, 0.0f, 0.0f,
                                              bgBottom, 0.0f, h, false));
    g.fillAll();

    // Subtle horizontal texture lines
    g.setColour (juce::Colour (0x08ffffff));
    for (float y = 4.0f; y < h; y += 6.0f)
        g.drawHorizontalLine ((int) y, 0.0f, w);

    // === Inset border (amp panel edge) ===
    g.setColour (juce::Colour (0xff1a1a1a));
    g.drawRect (0.0f, 0.0f, w, h, 2.0f);
    g.setColour (juce::Colour (0x20ffffff));
    g.drawRect (2.0f, 2.0f, w - 4.0f, h - 4.0f, 1.0f);

    // === Corner screws ===
    auto drawScrew = [&] (float cx, float cy)
    {
        const float r = 5.0f;
        g.setGradientFill (juce::ColourGradient (screwColour, cx - r, cy - r,
                                                  screwDark, cx + r, cy + r, true));
        g.fillEllipse (cx - r, cy - r, r * 2.0f, r * 2.0f);
        g.setColour (juce::Colour (0x40000000));
        g.drawEllipse (cx - r, cy - r, r * 2.0f, r * 2.0f, 0.8f);
        // Cross slot
        g.setColour (juce::Colour (0x60000000));
        g.drawLine (cx - 3.0f, cy, cx + 3.0f, cy, 1.0f);
        g.drawLine (cx, cy - 3.0f, cx, cy + 3.0f, 1.0f);
    };
    drawScrew (14.0f, 14.0f);
    drawScrew (w - 14.0f, 14.0f);
    drawScrew (14.0f, h - 14.0f);
    drawScrew (w - 14.0f, h - 14.0f);

    // === Metallic header strip ===
    const float stripY = 8.0f;
    const float stripH = 56.0f;
    juce::Rectangle<float> strip (30.0f, stripY, w - 60.0f, stripH);
    g.setGradientFill (juce::ColourGradient (headerLeft, strip.getX(), stripY,
                                              headerMid,  strip.getCentreX(), stripY, false));
    g.fillRoundedRectangle (strip, 4.0f);
    // Highlight edge
    g.setColour (juce::Colour (0x18ffffff));
    g.drawRoundedRectangle (strip, 4.0f, 1.0f);

    // === Title ===
    g.setColour (juce::Colours::white);
    g.setFont (juce::FontOptions (22.0f, juce::Font::bold));
    g.drawText ("SGA1566 10L", strip, juce::Justification::centred);

    // === Subtitle (layer count only, English) ===
    g.setColour (juce::Colour (0xffaaaaaa));
    g.setFont (juce::FontOptions (11.0f));
    g.drawText ("VST Distortion Sim | 10L TCN", 0, (int)(stripY + stripH + 2), (int) w, 18,
                juce::Justification::centred);

    // === Separator line below knobs ===
    g.setColour (juce::Colour (0xff333333));
    g.drawHorizontalLine ((int) h - 42, 30.0f, w - 30.0f);

    // === Bottom tech info ===
    g.setColour (juce::Colour (0xff5a5a5a));
    g.setFont (juce::FontOptions (10.0f));
    g.drawText ("RTNeural | FiLM conditioning | Snake activation",
                0, (int) h - 20, (int) w, 16, juce::Justification::centred);
}

void BlackstarMiniTCNEditor::timerCallback()
{
    const double dspMs   = audioProcessor.getProcessingTimeMs();
    const double sr      = audioProcessor.getSampleRate();
    const int    bs      = audioProcessor.getBlockSize();
    const double availMs = (sr > 0 && bs > 0) ? (bs / sr * 1000.0) : 0.0;
    const double pct     = (availMs > 0.0) ? (dspMs / availMs * 100.0) : 0.0;

    perfLabel.setText (
        juce::String::formatted ("DSP: %.3f ms / %.2f ms  (%.1f%%)", dspMs, availMs, pct),
        juce::dontSendNotification);
}

void BlackstarMiniTCNEditor::resized()
{
    const int knobSize  = 100;
    const int knobY     = 82;
    const int labelH    = 20;
    const int spacing   = 30;
    const int totalW    = knobSize * 2 + spacing;
    const int startX    = (getWidth() - totalW) / 2;

    gainSlider.setBounds (startX,               knobY, knobSize, knobSize);
    gainLabel .setBounds (startX,               knobY + knobSize + 4, knobSize, labelH);

    mixSlider .setBounds (startX + knobSize + spacing, knobY, knobSize, knobSize);
    mixLabel  .setBounds (startX + knobSize + spacing, knobY + knobSize + 4, knobSize, labelH);

    perfLabel .setBounds (0, getHeight() - 40, getWidth(), 16);
}
