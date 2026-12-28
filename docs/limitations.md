# Limitations

- Trained and evaluated on SNES captures through one cheap AV-to-HDMI converter chain.
- The output is not pixel-exact: a large share of native pixels still differs from the ground truth.
- The aligned logit sum assumes that motion between consecutive frames can be described by block motion vectors.
  It has no decay, so on long live sequences it ghosts moving sprites. The Rust live viewer turns it off by default.
- Scene cut detection is based on frame differences; fast scrolling can split a scene. Use the window mode then.
- The palette snap helps some games and hurts others (see the palette disclaimer in the README).
- Inputs are expected on the 240x512 working grid used during training.
