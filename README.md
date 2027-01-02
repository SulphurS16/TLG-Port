<h1 align="center">The Last Guardian PC Port</h1>

<p align="center">
  <a href="https://discord.gg/rSr5JhxxtZ"><img src="https://img.shields.io/badge/Discord-Join%20the%20server-5865F2?style=for-the-badge&logo=discord&logoColor=white" alt="Join the Discord" height="48"></a>
  &nbsp;&nbsp;
  <a href="https://github.com/SulphurS16/TLG-Port/releases/latest"><img src="https://img.shields.io/badge/Download-Latest%20release-2EA043?style=for-the-badge&logo=github&logoColor=white" alt="Download the latest release" height="48"></a>
  &nbsp;&nbsp;
  <a href="https://www.patreon.com/SulphurS16"><img src="https://img.shields.io/badge/Support-Patreon-FF424D?style=for-the-badge&logo=patreon&logoColor=white" alt="Support me on Patreon" height="48"></a>
</p>

<p align="center"><b><a href="https://discord.gg/rSr5JhxxtZ">Join the Discord</a></b> for news, help and more ports. <b><a href="https://github.com/SulphurS16/TLG-Port/releases/latest">Download the latest release</a></b> to play. Get the <b><a href="https://github.com/SulphurS16/Reshelve-Launcher">Reshelve Launcher</a></b> to have all my ports in one launcher.</p>

An unofficial native PC port of The Last Guardian (PS4) for Windows. The game's own code runs directly on your processor, and a renderer made for PC graphics cards draws it with Vulkan. There is no emulator in it.

**You need your own copy of the game.** The port contains no game files, no game code and no keys, and it doesn't decrypt your copy. It takes every release of the game with update 1.03, with its files decrypted. See the [install guide](docs/install.md).

Not affiliated with, endorsed or sponsored by Sony Interactive Entertainment, genDESIGN or any other rights holder. The Last Guardian is a trademark of Sony Interactive Entertainment.

## Features

- As many frames as your PC can make, or any limit you like. The game keeps its normal speed at every frame rate.
- Frames In Between, extra real frames drawn by your graphics card for smoother motion. They work on every card.
- All PC settings in the game's own menus and in the launcher. Nearly all take effect at once.
- Windowed, borderless or exclusive fullscreen with a choice of monitor, resolution and refresh rate.
- Any screen shape without stretching, ultrawide ones included. You choose where the HUD sits, how large it is and how large the menus are.
- NVIDIA DLSS, AMD FSR and Intel XeSS, for more speed or as anti-aliasing at full resolution.
- Ray-traced sun shadows and ambient occlusion.
- Sharper shadows and textures, farther detail, field of view and camera distance. Motion blur, depth of field, bloom, light shafts, fog and vignette can be turned off.
- HDR through the game's own HDR mode.
- Keyboard and mouse with raw mouse look and a pointer in every menu. Every key can be changed, and the game shows your own keys.
- Xbox, PlayStation, Nintendo and many other controllers by cable or Bluetooth, with vibration and their own button prompts.
- Low latency of the port's own, NVIDIA Reflex and AMD Anti-Lag 2.
- 5.1, 7.1 and headphone surround, and a choice of sound device.
- Trophies as achievements with a pop-up and a list.
- Cut content that is still in the game's files, each piece off at first.
- Automatic backups of your saves, and import of saves from elsewhere.
- Every language of your copy. The port's own menus and launcher speak 21.
- A launcher that checks your game, prepares its shaders and updates the port when you choose.

## Performance

On the test PC (Ryzen 9 5900X, RTX 4090) at 2560x1440 without upscaling and without a limit the game runs at about 380 frames a second on average over 56 places from the whole game. That is with Frames In Between on Automatic.

Before you play, the launcher prepares the game's shaders on your PC. This takes less than a minute on a fast PC and longer on others. It is needed once, and again after a new graphics driver or a new version of the port. You can play without it, but the game may stutter then.

## Known issues

- Nobody has played this version from start to finish yet. It was tested by scripts on one PC.
- AMD and Intel graphics cards, HDR screens and real controllers have not been tested.
- Only the American and the European release of the game were tested. The Japanese, Asian and Chinese ones should work.

See [all known issues](docs/known-issues.md). Found a bug? Here is [how to report it](docs/report-a-bug.md).

## Roadmap

Goals, roughly in order. They are aims, not promises or dates.

- Fix what players find first, above all on graphics cards nobody has tested yet.
- Ray-traced shadows for lamps and torches.
- A native Linux version that also runs on the Steam Deck.
- A native macOS version for Apple silicon.
- Mod support that never changes your game files.

## More

- [Install, update and uninstall](docs/install.md)
- [Controls](docs/controls.md)
- [System requirements](docs/requirements.md)
- [Known issues](docs/known-issues.md)
- [Building from source](docs/building.md)
- [How it works](docs/how-it-works.md)

The port is free software under the [GNU General Public License](LICENSE), version 3 or later, with an [added permission](docs/license.md) for DLSS and XeSS. That covers its own code, not the game. The licenses of what it is built with are in [THIRD_PARTY.md](THIRD_PARTY.md).

Please don't share game files, keys, decrypted files or download links in this project's issues or on the Discord.
