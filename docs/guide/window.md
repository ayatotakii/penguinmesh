# The window

The window follows the steps of the work, chosen in the bar at the top: **Geometry** › **Ridges** › **Surface** › **Volume**. The outliner on the left lists the parts and the meshes made from them: the eye of a row shows it in the 3D view, the icon tells what it is, and the dot of a mesh tells whether it is there, being generated, out of date (amber: made from ridges or sizes that have changed since; it stays to look at, but nothing is made from it or exported), or without the properties it must have (red; it can be looked at and exported all the same). The dot of a step in the bar at the top and the dot beside the result of the step tell the same in the same colors; green tells that the mesh is up to date and has the required properties, not how good it is, which the numbers of the result tell. Pointing at a patch in the outliner shows it alone in the view; a click selects it, and the step stays. The panel on the right holds the settings of the step, with **Generate** at its top in the Surface and Volume steps (in amber while the mesh is out of date) and the result, folded to one line, below the settings. Over the 3D view, a small bar has what belongs to the view, *Show* (what the view draws) and, in the Volume step, *Clip*; under it, in the Geometry and Ridges steps, a strip of icons has the tools of the step, which set what the pointer does in the view. Errors and warnings are listed in full under the outliner, in *Messages*, with a button under the title where something can be done about one, and *Show* before a line where it is known where that is: it marks the places in the view and turns the view to them. A right-drag turns the view: as a turntable around z, which stays up, or as a trackball, any way, as *Rotation* in the *View* menu sets; *Projection* there sees in perspective or orthographically. Both are kept for the user, whatever project is open. A click on the disc of an axis in the corner of the view looks along it, another click from the other side. **Undo** and **Redo** in the top bar tell, when pointed at, what they take back or do again; a right-click on either lists the steps in its direction, nearest first, to go back, or on again, through several at once. The name of the project is at the right end of the bar, after a dot (•) while it has changes that are not saved; a project that was never saved is *Untitled (not saved)*. The **AI** button at the right end of the top bar switches the connection for AI clients and tells whether it is on. *About* in the *Help* menu tells the version of the program. *Check for updates…* there asks GitHub whether a newer release is out and, if one is, gives a link to the page to download it from; it downloads and installs nothing, and the program asks nothing of the network at any other time. A page in a browser has no such check: it is the latest release whenever it is opened. Ridges are selected and drawn in the Ridges step only; patches are selected in the view in the Surface and Volume steps, and by their rows in the outliner in any step.

## Phones and tablets

The [browser version](https://ayatotakii.github.io/penguinmesh/app/) works on a touch screen.

| Gesture | What it does |
|---|---|
| One finger, dragged in the 3D view | Turns the view |
| Two fingers in the 3D view | Moves and zooms the view |
| Tap | Selects, as a click does |
| Double tap, with the Draw tool | Makes the line a ridge |
| Touch and hold | Opens the menu that a right-click opens, or shows the hint of a button |
| Swipe up or down over a panel | Scrolls it, whatever the finger is on |
| Drag sideways on a number | Changes the number; tap it to type a value |

The bar over the 3D view has extra buttons on a touch screen. With *Add* on, a tap adds an item to the selection or removes it. With *Box* on, dragging one finger draws a selection rectangle. With the Draw tool, *Done* makes the line a ridge, *Back* takes back the last tap, and *Cancel* drops the line.

In a small window, only one panel is open at a time, chosen at the bottom: *Outliner*, *Settings* (those of the step) or *Messages*. Tap its name again to close it and give the space to the 3D view. Drag the grip between the 3D view and the panel to resize them. The menus are under *Menu*. For large meshes, use the desktop version: a browser on a phone has little memory.

## The log of a session

What is done in the window is written to a log, one line for each action, with the results of generating as comments. `pmesh-gui --replay LOG` does the same again, undo and redo included, and shows what it leaves; it prints each line as it does it, and it saves and exports nothing. The log helps to find out afterwards which settings a mesh was made with, and to repeat what led to a failure. There is one file per run, in `~/.local/state/penguinmesh/logs/` on Linux, `~/Library/Logs/PenguinMesh/` on macOS and `%LOCALAPPDATA%\PenguinMesh\logs\` on Windows; the 30 newest are kept. "Copy the path of the log" in the File menu gives the file of the current run. Start with `--no-log`, or set `PENGUINMESH_LOG=off`, to write none. The command line (`pmesh`) writes no log.

## Pictures without a window

`pmesh-gui FILE --screenshot out.png` (a project or a surface file) writes a picture of the surface without opening a window; add `--surface` to generate and show the surface mesh, or `--volume` to generate the volume mesh as well and show it cut open.
