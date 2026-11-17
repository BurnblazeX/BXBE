# BXBE — notes for Claude

BXBE is the native rewrite of the BoxBlade engine. The old engine, **WebBXB**, is `B:\GitHub\Project-BoxBlade` (JS, three.js, WebGPU, TSL); it stays the visual and test reference until BXBE reaches parity (B4) and still gets occasional updates.

## Docs (outside the repo, CRLF line endings)

- **The plan:** `B:\Game Development\Boxblade\Engine\Docs\BoxBlade_BXBE_Plan.md` — decisions, tiers, stack, phases B0–B8, open questions. Read it before starting a phase.
- **The game:** `B:\Game Development\Boxblade\Web\Docs\` — `BoxBlade_Gameplay.md`, `BoxBlade_Rendering_Architecture.md` (how texel tracing works), `BoxBlade_World_Plan.md`, `BoxBlade_Lore.md`. §0 of each is the current state of WebBXB.
- **Edit the docs with Python** (read, normalise to `\n`, write back `\r\n`) or the Edit tool. `sed -i` in Git Bash strips the CRs. Check with `file`.
- Research is in `Web\Research`, maps (the terrain master `.pdn`) in `Web\Maps`.

## How the user works

- **Concise answers.** Each point once; no recap table plus the same in prose.
- **Never end on a choice box** (no `wrap_up` ask/actions): reasoning and options go in the reply text.
- **Work on `main`, uncommitted.** Commit and push only when the user says, one commit per finished feature.
- **Versions:** `src/version.h`, A##//##a (starts A00//00). Each commit bumps it and leads the subject with it, e.g. `A00//01: window, device and tiers`. Perf work takes a hotfix letter. Remind the user before a major bump.
- **Testing is headless:** tests, `--headless` runs, the control channel and screenshots. Don't drive the user's live window; the user tests by eye. Their eye is the bar: invisible precision loss is fine, a visible regression isn't.
- **Run only the relevant tests per change; the full suite before a push.** Plan first, then build without backtracking.
- **The user makes all art** (models, textures). Never make placeholder art; the code reads what they author.
- **Benchmarks:** several spots and every camera rotation (Q/E); judge by the worst view.
- **Ask which GPU/driver** when a bug could be driver-specific.

## Terms

- **Tile:** a 1.5 m block cell. **Grid** (BoxGrid): 3×3×3 cells of 0.5 m in a tile.
- **Texel density:** 24 texels a block in BXBE (6.25 cm); WebBXB was 12.
- **Tiers:** Tier A, hardware supported (Tier B on RT cores, plus whatever B can't do); Tier B, software supported (every WebBXB shader, tracing in compute); Tier C, neither supported (box light, voxel AO, no effects); Tier B- (or C+, name open), Tier B cut down for 30 fps on the phone target. They were Hardware, Software and Potato until 2026-11-14; WebBXB's docs still use the old names.
- **Zone** = what loads behind a loading screen; **region** = storage (32×32 chunks); **area** = camera settings.

## Code layout

`src/engine/` is the engine library (`bxbe_engine`, what the tests link); its dev tools (the editor, the side panel) are in `src/engine/tools/`. Engine = what any game on BXBE would use; `src/game/` only BoxBlade's own rules and content (it adds its own Debug sections). `src/game/` is BoxBlade on it: `Game` (game.h) owns the world, camera and game time and calls the pieces (player, art, smoke spells, torches, interior lift) and the engine's models and editor; each piece registers its own console commands. `src/main.cpp` is the program shell: arguments, window, device and tier, the dev commands, the frame loop, which calls `Game` each frame.

## Building

`cmake --preset windows`, `cmake --build --preset debug`, `ctest --preset debug` (needs `VCPKG_ROOT`; vcpkg is at `C:\vcpkg`, the Vulkan SDK at `B:\Programs\VulkanSDK`). Dev box: RTX 5060 Ti, Ryzen 9 5950X. Phone target: Snapdragon 6s 4G Gen 2 (Cortex-A73s, Adreno 610): Tier C at 60 fps, Tier B- (Tier B cut down, as many effects as fit) at 30. Phone test device: Dimensity 7300 Pro (Mali-G615 MC2, about 3x the Adreno 610).

- `VCPKG_ROOT` is set for the user but a session started earlier may not have it: set it per command.
- **Android:** `python tools/android/build_apk.py` (`--skip-native` to only repack, `--install` over adb) builds `build/android/BoxBlade-<version>.apk`: the `android` preset (arm64, API 28, Ninja from Visual Studio), SDL's Java glue from vcpkg's SDL source, no Gradle. SDK at `B:\Programs\Android\Sdk` (NDK 29, build-tools 36.1), debug key `B:\Programs\Android\bxbe-debug.keystore`. The phone's log: `adb logcat -s BXBE`. Don't use the SDK's `android` CLI (sdkmanager wraps it): it sends usage metrics unless given `--no-metrics`.
- **Linux (.deb):** `wsl -d Debian -u root -- sh tools/linux/build_deb.sh` (WSL has Debian 13) builds `build/deb/boxblade_<version>_amd64.deb` in a Debian 12 chroot (`/srv/bookworm`, ChromeOS's container): Clang 20 + static libc++ (Debian 12's GCC has no `<format>`), triplet `x64-linux-libcxx`, runs the tests, installs to `/opt/boxblade` with `/usr/bin/boxblade` and a desktop entry. From Git Bash pass `MSYS_NO_PATHCONV=1`.
- If the user's game is open, the Debug link fails (LNK1168, `bxbe.exe` locked): build and test Release (`--validation`) instead of closing their window.

## Testing tools (all in the console; `help` lists them)

- **Always pass `--store <scratch dir>`** so tests don't touch the user's tier, config or pipeline cache.
- `bxbe --headless [--size WxH] --frames N --store D +cmd +cmd`: no window; `+` lines run once it's up. Exit code 3 means validation errors.
- `bxbe --hidden ...`: a real window, not shown, with the dev UI; `after N <line>` delays a line by frames, `type <text>` types into the console through SDL.
- `screenshot <file.png>` (read the PNG to check by eye), `capture <name>` (needs `--renderdoc`), `trace <seconds>` (Tracy, dev builds), `gpuprofile`, `perf [0|1]` (the perf panel: frame time graph, device, tier, GPU passes; cvar `perf_graph`), `perf stats` (the last 3 s: fps, CPU sections, wait, GPU; headless too), `vsync 0` (uncapped: mailbox or immediate), `render_scale` (0.25-1; phones 0.5), `terrain_skip <mask>` (profiling: 1 sprite shadows, 2 glass tint, 4 box light, 8 textures, 16 sprite shadows from lights only; read `gpuprofile`), `modules`, `tiers`, `warmup` (+ `warmup_delay` to see the progress screen).
- `bxbe-ctl [--port N] [--json] "<line>"` drives a running game (control channel, 127.0.0.1:27350 by default). Headless runs leave it off: `+set control 1` with another `control_port` turns it on.
- Zones: `start_zone` (default `dev_level`) loads before the `+` lines, so headless runs start on it; `load <zone|file>`, `save [zone|file]`, `zone`; the ground: `stand <x> <z>`, `path <x y z> <x y z> [diag]`. Game time: `time [hour]`, `timescale`, `daycycle`; headless, a frame is one tick (times timescale). Bob walks in the tick, drawn between ticks, so `timescale` speeds him too. The camera: `cam`, `cam turn <quarters>`, `cam at <x> <z> [y]` (block columns, on block y if given, else the top: `cam at 10 38 0` is inside dev_level's building; settled at once, for screenshots; run it with `after 3` so the player's spawn doesn't move it back); Q/E and WASD (free cam) in the window. The box light: `boxlight 0|1` (a module cvar; it's saved in the store's config), `boxlight_stats`, `boxlight_bench off|sun|sky`. The player (Bob, from `assets/sprites/character`, spawned on the zone's start; walks 4 m/s, sprints up to 8): `hold <wasd> <frames>` walks it headless, `sprint [0|1]` (Shift in the window), `click <x> <y> [2]` is a left click at that pixel of the picture (picks the Grid cell, paths there: explore walks the 0.5 m Grid, `world/gridwalk.h`, battle will walk tiles; 2 is a double click, sprinting; the left button in the window, held to re-path, double-clicked and held to sprint), `hover <x> <y>|off` points the hover border there (a Grid cell; blue, yellow pop on a click), `char` (with its animation frame and sprint ramp), `freecam`; each animation's rate comes from `animations.json` (in `assets/sprites/character/` or a character's folder), else built-in (idle 2), else `sprite_fps`. Interiors: under a roof the roof and the walls facing the camera lift (cvar `interiors`). Smoke (cloud spells): `smoke cast <x> <z> [spell] [level]` (on that column's ground), `smoke at <px> <py> ...` (the tile at a pixel), `smoke clear`, `smoke <spell>` / `smoke level <n>` (what F casts on the hovered tile in the window; Shift+F clears), `smoke block <x> <y> <z>` (its share of smoke), `smoke` alone lists the clouds and the cubes drawn; the smoke's clock is game time, so `timescale` slows a roll-out. Lights (world/lights.h, D&D bright/dim bands): T (the Torch button on phones, `torch hold [0|1]`) lights or puts out the torch Bob carries; `torch <x> <z>` / `torch at <px> <py>` places a fixed one for testing or takes the one there away, `torch clear` takes the placed ones away, `torch` lists them; cvar `torch_light` (bright's irradiance, dim is half). Models (world/model.h, every `.bbmodel` under `assets/objects`, named by path: `decor/torch.bbmodel` is `decor_torch`; reloaded as files change): `models [reload]` (cubes, frames, light, warnings, placed, the zone's names not drawn yet), `model place <name> <x> <z> [yaw]` / `model at <px> <py> <name> [yaw]` (adds a zone row: it saves), `model remove <x> <y> <z>`. The editor (engine/tools/editor.h, WebBXB's keys): `editor [0|1]` (F1), `fly [at <x> <y> <z> [yaw pitch]] | fly speed <m/s>`; `edit` drives it by pixels (`edit select <material> [shape] [state]`, `edit select model <name>`, `edit at|place|remove|pick|cycle <px> <py>`, `edit row|box ...`, `edit undo|redo|save`); the side panel (engine/tools/panel.h, the user's layout): `panel [editor|debug|off]`, F1 the Editor tab, F2 Debug, phones Debug alone behind a left-edge arrow; icons from `assets/ui/icons/{materials,tiles,objects/<folder>}/<name>.png` (tiles per state: `slope_med`, `steps_2`), else drawn on the CPU (engine/render/icons.h). Dev builds save zones to the repo's `levels/` (BXBE is where levels are built): don't run `save` or `edit save` in tests without a file path. The art: `textures [reload]`, `asset_watch`; `--assets <dir>` reads another assets folder (put test textures in a scratch folder, never in `assets/`). Names look in the store's `levels/`, then the shipped `levels/` (copied from WebBXB).
- Golden data: `node tools/golden/make_golden.mjs B:\GitHub\Project-BoxBlade` reruns WebBXB's own code into `tests/golden/` and copies its levels; rerun it when WebBXB changes.
- Shaders: `shaders/shaders.list`; SPIR-V 1.3 with no optional capabilities (typed storage images, `SV_VulkanVertexID`, no `-g`), since the Adreno 610 may lack them.
