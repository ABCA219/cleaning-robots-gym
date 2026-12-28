# Changelog

## 0.1.0a3

- Set the local observation shape and episode horizon from the desktop viewer.
- Load training configs, viewer exports, and manifests from JSON or YAML.
- Add an optional movement trace, playback speed presets, and a timeline for completed steps.

## 0.1.0a2

- Use the same MDP for training, desktop viewing and recording. The default is the 7 × 7 dynamic preset.
- Load training configurations, benchmark manifests and saved viewer scenarios from JSON or YAML.
- Configure rectangular grids, multiple docks, local observation windows, continuous dirt, battery dynamics and reward components.
- Keep the seven-action order and the original 14-value encoding for the default 3 × 3 local window.
- Use the paper's reward and relocation rules in the viewer. Earlier desktop configuration files require migration to the benchmark format.
