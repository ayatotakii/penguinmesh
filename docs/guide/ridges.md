# Ridges and grid points

```
# Detect ridges and list them with the corners and patches they form
pmesh ridges samples/box_cylinder.stl
pmesh ridges samples/box_cylinder.stl --feature-angle 20 --json

# Edit ridges in the window
pmesh-gui samples/box_cylinder.stl
```

A surface that is opened in the window, or imported into a project, comes without ridges: on a large surface in a poor state, detection makes a great many ridges of no use, which are slow to work with. **Detect** in the Ridges step, or `pmesh project detect`, makes them when asked.

In the Ridges step, the tools are **Select** and **Draw**:

- **Detect** finds ridges from the feature angle, in place of all the ridges there are, those drawn by hand and their settings too (the button says how many it replaces: **Detect again (replaces 14 ridges)**); **Remove all ridges** removes them all, but for the ridges along the border of a part: once a part has ridges, its border edges (those with one triangle of it, also where parts are joined) and its edges with more than two triangles always have a ridge, which sets the spacing of the points along them. Removing a ridge leaves it where it runs along such edges (also with `pmesh project remove-ridge`), and a part that has ridges but lacks them there gets them.
- **Select** tool: click a ridge to select it, or drag a rectangle to select every ridge it touches (also hidden ones). Hold Shift to add to the selection; Shift-click removes a selected ridge; Ctrl+A selects all. Delete removes the selected ridges.
- **Draw** tool: click mesh points or mesh edges one after another to lay a line along mesh edges; what a click would add is shown as you move. A clicked edge becomes part of the line: the line goes to the end of the edge it reaches first, then along the edge. Between clicks the line keeps to the creases of the surface (edges where it folds, and its borders, count as shorter, up to half their length for a right angle or more); hold Alt for the plain shortest path. Double-click, Enter or right-click makes the line a ridge. Backspace takes back the last click, Esc drops the line. The view can be turned while adding.
- **Extend** tool: point at a mesh edge to see a line run on from it both ways, along the edge that turns least, until it meets a ridge or itself, or would turn by more than the corner angle; it keeps to the creases it meets (hold Alt to go straight on). A click makes the line a ridge.
- **Size for all ridges** divides every ridge into grid points about that far apart.
- With ridges selected, **Segments** gives each of them that number of segments, and **Size** gives each the number of segments that comes closest to that length, so ridges of different lengths get different numbers. **Last / first**, the length of the last segment divided by the first, makes the segments grow from one end to the other, and **Reverse** makes them grow the other way along each selected ridge. In the 3D view, a tag beside each selected ridge, and beside each ridge linked to one, shows its number of segments and their length: turning the wheel over either, dragging it sideways or typing changes that ridge alone (and the ridges linked to it), as one undo step until the pointer leaves the tag. A ridge that a new one splits keeps its segments: its pieces are divided as those stretches of it were, with the same segment length, a number of segments shared out by length, or segments that go on growing. The pieces also have the layers that were set along it, on the same sides. A new ridge that ends at ridges with a division of their own gets their segment length there (the length set for a ridge, or else that of its segment at that end; the shortest where several meet), growing from the one length to the other if both ends do; one that only meets ridges following the size of the model follows it too.
- Changing **Size for all ridges** replaces the segments and sizes set for single ridges. **Locked** protects a ridge from that, and from settings applied to several ridges at once.
- **Link** keeps ridges divided alike, for example the opposite ridges of patches that are to be quad grids, which need the same number of segments. With ridges selected, **Segments** links them to have the same number of segments from now on, and **Size** to have segments of the same length, so that longer ridges have more of them. A change to the division of one of them is then a change to all, also when **Size for all ridges** changes. They take the settings that the panel shows, those of the first of them in the outliner. The links they are in become one, so that the ridges linked to them are linked to all: linking ridges never takes a ridge out of a link, only **Unlink** does. Right-clicking a ridge in the 3D view or in the outliner opens the same in a menu, where the selected ridges take the settings of the ridge clicked, and **Select the linked ridges**; a right-click on a ridge that is not selected selects it alone. With the same number, ridges without one set get the mean of the numbers they would have each; with the same size, the least of their target lengths unless one is set. Where segments grow, they grow the same way along all the ridges of a link: a ridge whose line from start to end makes an obtuse angle with that of the first runs the other way and grows by the inverse ratio. Where this guess is wrong, **Reverse** puts it right: it acts on the selected ridges alone, which run the other way in their links from now on, so that the other ridges of a link stay as they are; to reverse a whole link, select its ridges first. **Unlink** takes the selected ridges out of their links, keeping their settings. A locked ridge can only be linked as the first, or in the link of the first. The 3D view draws the ridges linked to the selected ones dashed, and the outliner marks linked ridges. A patch set to a quad grid whose opposite ridges differ in their numbers offers, under its warning, to link the two. A ridge that is cut into pieces leaves its link, and a link of one ridge is none.
- **Save** writes the project: its parts, their ridges and the settings, to a `.pmesh.json` file you name, and the surfaces of the imported parts to the `.pmesh.geom` file next to it.

## Grid points on ridges

```
# Divide every ridge into segments of length 0.2 and report spacing and deviation
pmesh points samples/box_cylinder.stl --size 0.2
pmesh points samples/box_cylinder.stl --size 0.2 --vtk points.vtk

# Use the ridges, segment size and per-ridge settings of a project
pmesh points case.pmesh.json
```

The report lists, per ridge, the number of segments, the shortest and longest spacing, and the deviation: the largest distance of the ridge from the straight segments between its grid points.
