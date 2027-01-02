# Install, update and uninstall

[Back to the main page](../README.md)

## What you need

- Windows 10 or 11, 64-bit.
- A graphics card with Vulkan 1.3 and a current driver. See [System requirements](requirements.md).
- Your own copy of The Last Guardian for PS4 with update 1.03, with its files decrypted.
- About 1 GB of free disk space for prepared shaders, saves and backups.

Every release of the game works in the same way.

| Release | Number |
| --- | --- |
| America | CUSA03627 |
| Europe | CUSA03745 |
| Japan | CUSA05152 |
| Asia | CUSA04936 |
| China | CUSA04937 |

The update can be merged into the game's folder, or be in a folder of its own beside it or in it.

## Install

The easiest way is the [Reshelve Launcher](https://github.com/SulphurS16/Reshelve-Launcher), one launcher for all my ports. It installs this one and keeps it up to date. By hand it goes like this.

1. Download `TLG-Port-<version>.zip` from the [latest release](https://github.com/SulphurS16/TLG-Port/releases/latest).
2. Unzip it into a folder of its own, for example `C:\Games\The Last Guardian`.
3. Start `tlg-launcher.exe`. If Windows says "Windows protected your PC", click **More info**, then **Run anyway**. The programs are not signed.
4. Choose your game folder. The launcher checks it and says what is missing.
5. Click **Prepare Shaders** and wait until they are ready. It is needed once, and again after a new graphics driver or a new version of the port. Without it the game may stutter.
6. Click **Play**.

DLSS needs a file from NVIDIA. When you choose DLSS, the port offers to download it, once you accept NVIDIA's license. Later versions of the port find it too.

If DLSS can't start, the game runs without it and FSR takes its place. Choose DLSS again to try it once more.

The names of the trophies are locked in the game's files. Enter your own **PS4 Trophy Key** on the launcher's first page and the game shows them. It is optional.

## Update

The launcher offers a new version when there is one. You can also unzip the new version over the old one. Settings and saves stay.

Versions up to 0.8.3 don't offer it yet. Unzip the new version over them, or into a new folder, and start its `tlg-launcher.exe`. Your game folders, settings, keys and saves are found again.

## Uninstall

Click **Uninstall** in the launcher. It asks what to keep. Your game is never touched.

## Where things are

Settings, saves and their backups are in `%APPDATA%\TLG`. Prepared shaders and logs are in `%LOCALAPPDATA%\TLG`.

To keep everything in one place, put an empty file named `portable.txt` beside `tlg.exe`. All of it then goes into the folder `user` there.

The launcher's page **Saves** brings a backup back. **Import PS4 Save** there takes a decrypted save from a PS4.
