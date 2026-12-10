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

just the first frame (faster):

```
uv run python hw2_snowman.py --still
```

## files

- snowman_rig.py - builds the meshes, skeleton, skin weights and bone animation.
- hw2_skin.slang - gpu kernels for skinning, the hw2 rasterizer, shading and falling snow.
- hw2_snowman.py - runs everything each frame and saves the video.
- snowman.mp4 / frame_000.png - the rendered animation and first frame.
