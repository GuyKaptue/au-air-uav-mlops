Place the promoted model here before `docker build` (the build copies this directory into the image):

- `model.onnx`
- `model.onnx.meta.json`  (written by `python -m uav_mlops.cli package` / `write_model_meta`; contains the SHA-256,
  class names, input size). The service refuses to become ready if the hash does not match.

Model files are not committed to Git.
