# Architecture

## Fixed preprocessing

The input is converted to YCbCr. A learned 3x3 matrix and bias calibrate the colour, a guided filter smooths
chroma using luma as the guide, and an unsharp mask sharpens luma near edges detected by a Sobel filter.

## Restoration core

- Luma branch: 2x pixel unshuffle, 8 convolutional layers with 48 channels and PReLU activations.
- Chroma branch: 4x pixel unshuffle, 4 convolutional layers with 16 channels, input conditioned on luma.
- The output is a residual added to the preprocessed input.
- One residual adapter block refines the RGB output.

## Colour-edge head and luma-guided chroma filter

A 1x1 convolution on the luma features followed by 2x pixel shuffle predicts colour-edge logits. Guided by these
edges and by the input luma, a horizontal joint bilateral filter adjusts the I/Q chroma of the restored image.

## Native level head

A small convolutional head works on the native grid (pairs of columns) and outputs, for each of the 3 channels,
logits over the 32 native levels. A fixed quadratic prior centred on the restored value is added to the logits.

## Temporal stage

The aligned logit sum (see [pipeline](pipeline.md)) combines the logits of consecutive frames.

## Weights

`weights/lazarus_v1.0.pt` stores only the network parameters (state dict) with English names, without optimizer state or
training metadata.
