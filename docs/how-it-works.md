# How it works

[Back to the main page](../README.md)

The port isn't built from the game's source code. It runs the game's own program from your copy.

The PS4 has a processor of the same kind as a PC, so the game's code runs directly. What the game expects from the console around it is written anew for PCs. That covers memory, threads, sound, saves and controllers.

Two of Sony's libraries lie beside the game's program in your copy and still run as they are, the C library and the one that reads the game's files. They are to be replaced later.

The renderer takes over where the game's engine asks for something to be drawn. The engine says what to draw, and the port draws it with Vulkan. The game's shaders are translated on your PC from your files.

Changes to the game's code are made in memory as it starts. They keep the game's speed right at every frame rate, add the settings pages and the mouse, and mend a few crashes of the game's own. A program they don't fit is left alone.

Nothing from the game is in this repository.
