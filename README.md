# cse167 final - snowman

snowman waving in the snow, animated with linear blend skinning and rendered with our hw2 rasterizer.

## how to run

on mac you need vulkan first (only once):

```
brew install molten-vk vulkan-loader
```

then in every new terminal:

```
export DYLD_LIBRARY_PATH=/opt/homebrew/lib
export VK_ICD_FILENAMES=/opt/homebrew/etc/vulkan/icd.d/MoltenVK_icd.json
```

render the video (makes snowman.mp4 and frame_000.png):

```
uv run python hw2_snowman.py
```

other options:

```
uv run python hw2_snowman.py --still     # just the first frame
uv run python hw2_snowman.py --smooth    # no snow texture, for comparing
uv run python validate.py                # skinning checks, makes validation.png
```

## files

- snowman_rig.py - builds the meshes, skeleton, skin weights and bone animation.
- hw2_skin.slang - gpu kernels for skinning, the hw2 rasterizer, shading and falling snow.
- hw2_snowman.py - runs everything each frame and saves the video.
- validate.py - tests the skinning against known answers and makes the plots.
- snowman.mp4 / frame_000.png - the rendered animation and first frame.
- validation.png - plots from validate.py.
- snow_texture_comparison.png - before/after of the snow texture.
