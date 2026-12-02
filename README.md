# PenguinMesh

A next-generation mesh generator for the AI era: unstructured meshes for numerical simulation, written in Rust. Early development.

PenguinMesh aims to be easy to use, high in quality and rich in features. Everything it does is available from the command line with machine-readable output, so people and AI agents can drive it alike. The meshing methods are not fixed in advance; they follow what measurably works best.

Today PenguinMesh can inspect an STL, OBJ or VTK (`.vtk`, `.vtp`) surface, extract its ridges (feature lines), and edit them in a 3D window.

## Build

Install [Rust](https://www.rust-lang.org/tools/install), then:

```
cargo build --release
```

The executables are `target/release/pmesh` (command line), `target/release/pmesh-gui` (window) and `target/release/pmesh-mcp` (the MCP server through which an AI client works on the window).

## Usage

```
# Inspect a surface: holes, non-manifold edges, inconsistent orientation, triangle quality
pmesh info samples/box_cylinder.stl
pmesh info samples/box_cylinder.stl --json

# Convert for ParaView, with per-triangle quality as cell data
pmesh convert samples/box_cylinder.stl out.vtk
```

### Ridges

```
# Detect ridges and list them with the corners and patches they form
pmesh ridges samples/box_cylinder.stl
pmesh ridges samples/box_cylinder.stl --feature-angle 20 --json

# Edit ridges in the window
pmesh-gui samples/box_cylinder.stl
```

A surface that is opened in the window, or imported into a project, comes without ridges: on a large surface in a poor state, detection makes a great many ridges of no use, which are slow to work with. **Detect** in the Ridges step, or `pmesh project detect`, makes them when asked.

The window follows the steps of the work, chosen in the bar at the top: **Geometry** › **Ridges** › **Surface** › **Volume**. The outliner on the left lists the parts and the meshes made from them: the eye of a row shows it in the 3D view, the icon tells what it is, and the dot of a mesh tells whether it is there, being generated, out of date (amber: made from ridges or sizes that have changed since; it stays to look at, but nothing is made from it or exported), or without the properties it must have (red; it can be looked at and exported all the same). The dot of a step in the bar at the top and the dot beside the result of the step tell the same in the same colors; green tells that the mesh is up to date and has the required properties, not how good it is, which the numbers of the result tell. Pointing at a patch in the outliner shows it alone in the view; a click selects it, and the step stays. The panel on the right holds the settings of the step, with **Generate** at its top in the Surface and Volume steps (in amber while the mesh is out of date) and the result, folded to one line, below the settings. Over the 3D view, a small bar has what belongs to the view, *Show* (what the view draws) and, in the Volume step, *Clip*; under it, in the Geometry and Ridges steps, a strip of icons has the tools of the step, which set what the pointer does in the view. Errors and warnings are listed in full under the outliner, in *Messages*, with a button under the title where something can be done about one, and *Show* before a line where it is known where that is: it marks the places in the view and turns the view to them. A right-drag turns the view: as a turntable round z, which stays up, or as a trackball, any way, as *Rotation* in the *View* menu sets; *Projection* there sees in perspective or orthographically. Both are kept for the user, whatever project is open. A click on the disc of an axis in the corner of the view looks along it, another click from the other side. **Undo** and **Redo** in the top bar tell, when pointed at, what they take back or do again; a right-click on either lists the steps in its direction, nearest first, to go back, or on again, through several at once. The name of the project is at the right end of the bar, after a dot (•) while it has changes that are not saved; a project that was never saved is *Untitled (not saved)*. The **AI** button at the right end of the top bar switches the connection for AI clients and tells whether it is on. Ridges are selected and drawn in the Ridges step only; patches are selected in the view in the Surface and Volume steps, and by their rows in the outliner in any step.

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

### Projects and parts

A project (`.pmesh.json`) is a list of parts. A part is a surface imported from a file or a box or sphere made in the program, for example as the outer boundary of the region to mesh around a body. Surfaces are read from `.stl`, `.obj`, `.vtk` (legacy VTK) and `.vtp` (VTK XML PolyData, with its numbers as text, as base64 or as raw appended data, also compressed with zlib) files. A `.vtk` file may also be a volume mesh (of tetrahedra, pyramids, prisms and hexahedra): its surface is the part, the faces that belong to one cell only, facing out; quadrilateral faces stay quadrilaterals, and a patch kept as it is (`keep`, below) keeps them. A file is read once, when it is imported: the project keeps the surface in its geometry file (`case.pmesh.geom` next to `case.pmesh.json`, binary), so the file can be moved or changed afterwards, and a volume mesh is not read again for its surface. The project file itself stays text: the parts, their ridges and the settings, with where each imported part came from. Move the two files together. Every command that takes a surface file also takes a project, and then works on all its parts together.

In the window, the **Outliner** lists the parts and the generated meshes. The window starts with a project without parts, as **File › New** makes one. Parts are added in the Geometry step, with **Add**: **Files…** (or dropping files on the window) adds surface files as parts; **Box**, **Sphere** and **UV sphere** add a shape of size 1 about the origin (a box from -0.5 to 0.5, a sphere of radius 0.5), whose dimensions can be changed, for example into an outer boundary around the other parts. A sphere is made of triangles of about one size; a UV sphere has meridians round the z axis and bands from pole to pole, in numbers that can be set (`pmesh project add-uv-sphere`). The new part is not selected, so that the parts inside it are not drawn faded. The settings of the part selected in the outliner, or by a click on it in the view, are shown there too; the selected part keeps its colors, and the others are drawn faded toward gray. A part is removed with **Remove** there, from the menu that a right-click on its row opens, or, in the Geometry step, with the Delete key; Undo brings it back. Faces of an imported part can be removed too: with the tool *Pick connected faces* in the strip over the 3D view in the Geometry step, a click selects the face under the pointer and every face connected to it across shared edges (Shift adds to the selection), and **Remove faces** or the Delete key removes them. Ridges whose edges are all left stay, with their settings; the others go (`pmesh project remove-faces case.pmesh.json --connected body:12`, the faces connected to triangle 12 of the part `body`). A part can be hidden or made see-through; hidden parts are meshed all the same. A part can have a **mesh size** of its own, the target edge length on its ridges and in its faces; a new box or sphere gets one of a fifteenth of its size, so that an outer boundary comes out much coarser than the body. An imported part keeps the name of the file it came from: **Restore** reads it again from that file, in place of the surface the project keeps, so that what was cut off, removed or turned over is back. The part then is as when it was imported, without ridges and settings of patches; its name, sizes and transform stay. A part whose file is not there any more is refused, as is one that was not read from a file, such as a box that was cut (`pmesh project restore case.pmesh.json body`). In the outliner, a part opens to show its ridges and the faces between them; clicking a ridge there selects it in the Ridges step.

A part can be placed with **Scale**, **Mirror**, **Rotate** and **Move** under its settings: it is scaled, then rotated about the x, y and z axes, then moved, all about the origin. The surface is not changed; the project keeps the transform, and the ridges and patch settings stay with the part. Mesh sizes are not scaled with it: they are meant for the part as placed. **Duplicate** adds a copy of the part with its ridges and settings, at the same place, to be moved from there (`pmesh project transform` and `pmesh project duplicate`).

Parts whose borders lie on each other are joined there, and stay parts: where border edges of different parts (edges with one triangle of their part) have both ends at exactly the same places, the ends are one point of the surface that is meshed, so that a part and a face that closes it, or a part and its mirror image, enclose one region. No tolerance is used; parts that only touch in points, or nearly, stay apart, and the open edges are reported. The joined edges bound the patches, so that every patch lies on one part and keeps its settings, and have a ridge, as every border of a part that has ridges. A ridge along joined edges is kept by the first of the parts in the list; where both parts have one, that of the first stays. `pmesh info case.pmesh.json` tells along how many edges parts are joined (*Joined edges* under *Surface* in the Geometry step).

Parts can be cut at planes, for example to mesh half or a quarter of a shape that is the same on both sides, so that settings need to be made once. Under **Cut** in the Geometry step, switch on a plane across X, Y or Z, or several, and give each its coordinate and the side that stays. The view is cut there at once, and follows as the coordinate is dragged, while the parts stay whole: they can still be moved, resized and added to, as boxes and spheres can. The planes are drawn in the view, each with a stem that points to the side that goes. The view is cut in the Geometry step only; the other steps show the parts as they are.

**Cut and close** then cuts the parts: at every plane that is on, one after the other, every part is left with what lies on the side that stays, and the borders in the plane are closed with faces, added as a part (*cap*). Triangles that a plane passes through are cut along it, and the border this leaves has exactly the coordinate of the plane. A part that is cut is kept as it is placed, without its transform, and a box or sphere becomes a surface; ridges are left as far as their edges are, and a part with nothing on the side that stays is removed. At a second plane the faces that closed the first are cut with the parts. All of it is one step to undo.

A point is on a side of a plane or in it as its coordinate compares with that of the plane, without a tolerance. Points that belong on the plane and lie beside it by the rounding of a file would be cut apart from it, and leave triangles without area, or nearly, along the border. **Snap** (`--snap`) is the distance within which points are moved onto a plane, straight across, before the parts are cut; 0, which it is unless set, moves none. A cut tells how near the nearest point beside the plane lies, and one that would leave triangles without area, or make points that the coordinates cannot tell from points beside the plane, is refused. A part that came in already cut, with a border that lies beside the plane, is put onto it in the same way.

**Borders** lists the borders of the surface of all parts: the edges with one triangle that hang together, as around a hole. They are drawn in the view, those chosen in the list brighter. **Close chosen** and **Close all … borders that lie in planes** close borders with faces, which are added as a part of their own (*cap*), joined to the parts it closes; its name is the name of that boundary. Only borders that lie in a plane across an axis can be closed, as a cut leaves them. The borders in one plane are closed together: what lies inside an odd number of them is filled, so that the border of a body inside the border of an outer boundary stays a hole in the face. The faces go round the outermost borders as the surface there asks; a body inside that is turned to its own outside faces the other way, and its faces are turned over, so that the parts and the face that closes them face one way all round the region. No points are added.

```
pmesh project cut     case.pmesh.json --axis y --at 0 --keep above
pmesh project borders case.pmesh.json
pmesh project fill    case.pmesh.json --name symmetry
```

The **Knife** of the Geometry step (in the strip of tools over the 3D view) cuts a line into the surface of a part without taking anything away: the triangles along the line are split, so that the part gets points on the line, joined by edges. It is for ridges that run where the surface has no points: after a line is cut, the Draw tool of the Ridges step can lay a ridge through its points. A drag in the view draws the line, from anywhere to anywhere: it may begin and end beside the part, and is cut wherever the part is seen under it, out to the border of the surface or to the edge where the surface turns away from the eye. A line drawn by hand is cut as the few straight pieces that follow it; with Shift it is one straight piece from where the drag began, and with *X*, *Y* or *Z* (or the keys in the view) one straight piece along that axis as the view shows it. Points are made only where the line crosses edges of the surface, where it turns, and where it begins or ends on the part; there it begins or ends at a point or an edge of the surface if the pointer is close to one. With *Cut through* (or the key *C* in the view), the line is cut into all of the part under it, into the faces behind those that are seen as well: a line drawn across a blade goes all round it, as the section of the blade in the plane of the line and the eye. Esc drops the line while it is drawn. The line is cut into one part, the first it is seen over; where another part hides that one, the line stops and goes on behind it. The shape stays exactly as it is, and ridges and the settings of patches stay with it; like a part that is cut at a plane, a part that got a line is kept as it is placed, without its transform.

```
pmesh project knife case.pmesh.json --part wing --through 0.2,0.3,1 --through 0.9,0.6,1 --along 0,0,-1
pmesh project knife case.pmesh.json --part wing --through -1,0.3,1 --through 2,0.6,1 --from 0.5,0.5,9
pmesh project knife case.pmesh.json --part wing --through -1,0.3,1 --through 2,0.6,1 --from 0.5,0.5,9 --cut-through
```

A place is a position or the number of a point of the part. With `--from`, the line is drawn over the part as it is seen from that position, straight from each place to the next, and the places may lie beside the part, as in the window; `--steps` tells how many looks are taken along each piece to find where the part is seen. With `--along`, the places are put on the nearest place of the surface, and between two of them the line follows the surface in the plane through both that holds the direction. The numbers of the points along the line are printed as `pmesh project add-ridge --through` takes them.

The same can be done from the command line, one step at a time. A ridge keeps its number while other ridges are added or removed, and can be given a name to refer to it by:

```
pmesh project import  case.pmesh.json samples/box_cylinder.stl
pmesh project detect  case.pmesh.json
pmesh project add-box case.pmesh.json --min -2,-2,-1 --max 4,3,3 --name farfield
pmesh project list    case.pmesh.json
pmesh project hide    case.pmesh.json farfield
pmesh project duplicate case.pmesh.json box_cylinder
pmesh project transform case.pmesh.json box_cylinder_2 --scale 0.5 --rotate 0,0,45 --translate 3,0,0
pmesh project set     case.pmesh.json --part farfield --mesh-size 0.5
pmesh project remove-ridge case.pmesh.json --ridge 0,3
pmesh project add-ridge    case.pmesh.json --part box_cylinder --through 12,40,7
pmesh project add-ridge    case.pmesh.json --part box_cylinder --along 12,13
pmesh project set          case.pmesh.json --size 0.2 --ridge 5 --segments 16 --growth 2
pmesh project name-ridge   case.pmesh.json --ridge 12 --name rim
pmesh project set          case.pmesh.json --ridge rim --segments 24
pmesh project link         case.pmesh.json --ridge 3,7,12 --same segments
pmesh project reverse      case.pmesh.json --ridge 7
pmesh project unlink       case.pmesh.json --ridge 12
pmesh ridges case.pmesh.json
```

`add-ridge` joins points that are not neighbors as the Draw tool does, keeping to the creases of the surface; with `--shortest` it takes the plain shortest path along mesh edges. With `--along A,B` it runs a line on from the mesh edge between the two points as the Extend tool does (`--straight` to go straight on, whatever the creases). `link` and `unlink` are **Link** and **Unlink** of the window, and `reverse` is **Reverse**; `pmesh ridges` lists the links, each with its ridges and those of them that run the other way.

Recipes saved by earlier versions are taken over with `pmesh project import case.pmesh.json part.stl --recipe part.recipe.json`.

### Grid points on ridges

```
# Divide every ridge into segments of length 0.2 and report spacing and deviation
pmesh points samples/box_cylinder.stl --size 0.2
pmesh points samples/box_cylinder.stl --size 0.2 --vtk points.vtk

# Use the ridges, segment size and per-ridge settings of a project
pmesh points case.pmesh.json
```

The report lists, per ridge, the number of segments, the shortest and longest spacing, and the deviation: the largest distance of the ridge from the straight segments between its grid points.

### Surface mesh

```
# Fill the patches (the parts of the surface between ridges) with triangles of about the given size; the grid points on the ridges are kept
pmesh surface samples/box_cylinder.stl --size 0.1 -o surface.vtk
pmesh surface case.pmesh.json --max-size 0.3 --json
```

The report of `pmesh surface` tells, with every count of folds and of faces that cut each other, the first place to look at; with `--json` it gives the first ten of each and the middle of the triangle with the smallest angle (`places`).

Surfaces are written as `.vtk` (with the quality of every triangle as cell data; binary unless `--ascii` is given), `.obj` or `.stl`. A generated mesh is written only where `-o` says: it is not saved with the project, which holds the settings it is made from. A part is written out with:

```
pmesh project export case.pmesh.json body.obj --part body
```

The report lists the properties the mesh must have (ridge points kept, a valid surface without self-intersections) and its quality (smallest angle, shape, edge length against the target size).

The points of the surface mesh of a patch lie on the flat triangles of its part, or, with **Fit to a smooth surface**, on a smooth surface through the part's points, made from the normals of its triangles (PN triangles): a coarse cylinder or sphere comes out round. It is set for the patches selected in the Surface step (click them in the view or in the outliner), with how their faces are made. Flat faces stay exactly as they are; a crease that is not a ridge counts as smooth and comes out rounded. `pmesh ridges` lists it for every patch.

```
pmesh project set case.pmesh.json --patch 2,5 --curved true
pmesh project set case.pmesh.json --part body --curved false    # all patches of the part
```

A patch of a project can instead be filled with a structured grid of quadrilaterals, in rows and columns. This needs a patch whose border is exactly four ridges, each of which becomes one side of the grid, with the same number of segments on opposite ridges; the corners of the grid are where the ridges meet, and no angle is looked at. A patch that does not qualify cannot be set to a grid: `pmesh project set` refuses it with the reason (for example the number of ridges of its border, the numbers of segments of two opposite ridges, or a triangle of the surface with all its corners on one ridge) and changes nothing, and `pmesh ridges` tells for each patch of a project with a segment size whether it can be a grid. If the ridges or their division change afterwards so that a patch set to a grid cannot be one any more, the patch stays set, `pmesh project set` and `pmesh ridges` warn of it, and `pmesh surface` makes no mesh and gives the reason; it never falls back to triangles. Patches are given by their number as `pmesh ridges` lists them, or as `PART:TRIANGLE`, the patch that holds that triangle of the part's own surface, which is also how the project keeps the setting, so that it stays when ridges change:

```
pmesh project set case.pmesh.json --patch 0,3,box_cylinder:4 --patch-method structured-quads
pmesh project set case.pmesh.json --patch 3 --patch-method triangles
pmesh surface case.pmesh.json -o surface.vtk
```

A patch of any shape can instead be mostly quadrilaterals (*quad-dominant*): its triangles are made as for any patch and then merged two by two into quadrilaterals, as many as can be among the pairs that make good ones; triangles stay where no partner makes one. A pair is merged only if none of the angles of its quadrilateral is further from a right angle than (1 − *q*) × 90°, where *q* is set with `--quad-threshold` (from 0 to 1, default 0.5, which allows 45° to 135°); a higher value leaves more triangles. The project keeps it (`pmesh project set --quad-threshold`), and `pmesh surface --quad-threshold` overrides it for one run. The points inside are then smoothed (`--dominant-smoothing`, default 5 rounds), keeping every corner convex. A patch whose border has an odd number of segments always keeps at least one triangle:

```
pmesh project set case.pmesh.json --patch 6 --patch-method quad-dominant
pmesh project set case.pmesh.json --patch 5 --patch-method keep
pmesh project set case.pmesh.json --quad-threshold 0.6
```

The report then lists the quadrilaterals too: whether all their corners are convex (required), their scaled Jacobian, angles, warp and edge ratio, how many points inside have four quadrilaterals, and for quad-dominant patches the share of their faces that are quadrilaterals and the smallest angle of the triangles left. A `.vtk` file has them as quadrilateral cells, an `.obj` file as faces of four points; an `.stl` file takes each one as two triangles split along its shorter diagonal. The volume mesh puts a pyramid on each (see below). A patch of a surface that is a mesh already can keep its faces as they are (*keep*): they go into the surface mesh unchanged, and the ridges around the patch have their own points as grid points, whatever their division, so that the patches beside it are made to fit them. In the window, each patch in the outliner has a selector for *Triangles*, *Quad grid*, *Quad dominant* or *Keep*, and *Quad quality* in the Surface step sets the threshold; *Quad grid* cannot be chosen for a patch that cannot be a grid, and the reason shows when the pointer rests on it. A patch that was set to a grid and cannot be one any more has a warning mark with the reason, and its warning in *Messages* has buttons that put it right where that can be done in one way: to give a ridge across the patch the number of segments of the ridge opposite it, or to set the patch to triangles; the Surface step tells beside **Generate** that generating will fail until then. Patches are selected by their rows in the outliner (*patch 3*, after a square of its color; Shift-click for a range, Ctrl-click to add or take away one), and in the 3D view in the Surface and Volume steps: as ridges are, a click selects one, a drag selects those seen in the rectangle, Shift or Ctrl adds to the selection, Ctrl+A selects all and Esc none. While patches are selected, they keep their colors and the others are drawn faded toward gray; with *Color by patch* off, they are tinted in the color of selections. Where ridges are not drawn, as in the Surface and Volume steps, a line in the color of selections goes round them, over the grid points. Under *Selected patches* in the Surface step, *Faces* sets how the faces of all the selected patches are made at once, as one step to undo.

#### Layers along ridges

A patch can have *layers* along a ridge: rows of thin quadrilaterals, the first of a given height, each higher than the one below by a constant factor, for resolving what changes fast across the ridge but slowly along it. The rest of the patch is meshed as before, outside the layers. Layers are set for each side of a ridge: its *left* and *right* are as seen walking along it from its start on the outside of the surface, and `pmesh ridges` lists the patch on each side and the layers set.

```
pmesh project layers case.pmesh.json 12 --side right --first-height 0.002 --growth 1.2 --layers 8
pmesh project layers case.pmesh.json 3,4,5 --first-height 0.002 --layers 8   # both sides
pmesh project layers case.pmesh.json 12 --side right --remove
```

The layers are made as set, also where they are thick on a curved patch: they follow it. Fewer are made only where the layers would leave the patch, where a quadrilateral would not be valid, and where layers from two ridges would meet; neighboring rows differ by one layer at most, with a triangle where they do. Where a ridge with layers meets another ridge at a corner where the patch has an angle of 135 degrees or less, the grid points of the other ridge next to the corner move to the heights of the layers, so that the side of the layers lies on it (`pmesh points` shows them); where both have layers, a block of quadrilaterals fills the corner. Layers from both sides of a ridge that end on the same end of it share its grid points: they must have the same first height and growth, and may differ in their number of layers. At a wider corner, also where the patch goes on almost straight or turns outward, the layers go down to none, or follow the corner round if the next ridge has layers too. Patches made as structured grids cannot have layers. The report of `pmesh surface` lists what was made on each side of a ridge, and the places with fewer layers than set. How the layers end at a corner can also be set for each corner of a patch, whatever its angle: along the ridge beside them, or not along it. `pmesh ridges` lists the corners of patches where layers end, with the angle there and how they end:

```
pmesh project layer-end case.pmesh.json 8 10 along       # corner 8, patch 10
pmesh project layer-end case.pmesh.json 8 10 not-along
pmesh project layer-end case.pmesh.json 8 10 auto        # as the angle decides
```

Ending along the ridge beside where the patch has an angle of 180 degrees or more, and not along it on a structured grid, are refused when the surface mesh is made.

In the window, the Ridges step shows, under *Layers along ridges*, the patches beside the selected ridges with their colors: a click on the line of one sets layers in it along every selected ridge it lies beside, and pointing at the line shows the patch alone in the view. The *First height*, *Growth ratio* and *Layers* below are for the layers in all these patches. With *Separate values for each patch*, every patch has fields of its own, so that the layers on the two sides of a ridge can differ; they are apart too whenever they differ. *Copy* (two sheets) keeps the values of the fields and *Paste* (a clipboard) gives them to other layers: to the other side, to the layers of ridges selected afterwards, or to volume layers. New layers start as the values of the layers that they would meet on a ridge, if there are any, so that they fit them, else as the values set last; *Remove layers* takes the layers away, and *Copy to* gives the layers of a patch to every ridge beside it, to the other patches beside the selected ridges, or to all layers. Where layers that meet on a ridge differ, the warning in *Messages* comes with *Align the layers they meet*, which gives them the first height and growth of the selected ridges, keeping their numbers of layers. Beside the fields, a picture stacks the cells of the layers on one segment of the ridge in their shape, as wide as the spacing of the grid points; the outermost cell is the one to look at, as the triangles beyond the layers are about as long as it is wide. The line under it gives the height of that cell and its height divided by its width, the spacing of the grid points, and *Match spacing* sets the number of layers that brings the two nearest to each other. The view draws the layers in orange before the surface mesh is made, as it will make them, except that it makes fewer where layers meet other layers (*Layers along ridges* under *Show* turns them off); *Drawn* tells how many there are on the selected ridges. The outliner marks ridges with layers. After generating, the warning in *Messages* that fewer layers were made than set comes with *Show*, which marks the places and turns the view to them. The method is in the theory manual `docs/theory/layers.md`. Under each patch with layers, the corners of the patch at the ends of the selected ridges are listed in a table, *Corners where the layers end*, folded until it is opened, with the angle there and a box that tells whether the layers end along the ridge beside them; a click sets it for that corner, and *Auto* lets the angle decide again.

In the window, **Generate** in the Surface step does the same in the background; the eye of the surface mesh in the outliner switches between the result and the parts (under it, the parts and their patches are listed, each with an eye that shows or hides its faces in the surface mesh, the eye of a part those of all its patches; under a part that is hidden the eyes are closed, and opening one shows the part too), and **File › Export…** saves it as `.vtk` (binary or text), `.obj` or `.stl`: a dialog of the window asks for the format, then for the file. **File › Export…** writes what is worked on, and names it: the surface mesh in the Surface step, the volume mesh in the Volume step, and the part selected in the outliner in the Geometry and Ridges steps. **Save** writes the project file and its geometry file and nothing else: the settings of the meshes and the view are saved, the meshes are not, and are generated again after opening. **Fit view** shows the whole of what is selected (ridges, patches or faces in their step, else the part selected in the outliner), or, with nothing selected, of what the view draws now, without what is hidden; the direction of the view stays. Changing the ridges, their division, *Max edge length*, *Size gradient* or *Quad quality* leaves the generated mesh out of date, and the volume mesh made from it too. Ridges and corners are drawn in the Ridges step only, and grid points in the Ridges and Surface steps (where the surface mesh has them as its points); *Show* over the 3D view has them there. The Geometry step shows the parts alone, and the Volume step the meshes without them.

What is done in the window is written to a log, one line for each action, with the results of generating as comments. `pmesh-gui --replay LOG` does the same again, undo and redo included, and shows what it leaves; it prints each line as it does it, and it saves and exports nothing. The log helps to find out afterwards which settings a mesh was made with, and to repeat what led to a failure. There is one file per run, in `~/.local/state/penguinmesh/logs/` on Linux, `~/Library/Logs/PenguinMesh/` on macOS and `%LOCALAPPDATA%\PenguinMesh\logs\` on Windows; the 30 newest are kept. "Copy the path of the log" in the File menu gives the file of the current run. Start with `--no-log`, or set `PENGUINMESH_LOG=off`, to write none. The command line (`pmesh`) writes no log.

`pmesh-gui FILE --screenshot out.png` (a project or a surface file) writes a picture of the surface without opening a window; add `--surface` to generate and show the surface mesh, or `--volume` to generate the volume mesh as well and show it cut open.

### Volume mesh

```
# Fill the region enclosed by a closed surface mesh with tetrahedra; the faces of the surface stay
pmesh volume surface.vtk -o volume.vtk
pmesh volume surface.vtk --max-size 0.3 --growth 0.2 --json
```

With `--cubes` (or `pmesh project set --volume-cubes true` for a project, *Cubes inside* in the window), the inside is made of cubes of several sizes first, along the axes: the leaves of an octree, each as large as the edge length allows where it is. The surface mesh and the layers stay as they are, and only what is left between the cubes and them is filled with tetrahedra. Where two sizes of cubes meet, the larger cubes are divided into pyramids and tetrahedra around a point in their middle, so that all cells fit and none has a point in the middle of a face or an edge of another; the angles between the faces of these cells are between 45 and 120 degrees. With `--joining transition-patterns` (`--volume-joining transition-patterns` for a project, *Transition patterns* in the selector beside *Cubes inside* in the window), the larger cubes are divided by the transition patterns of González and Lobos instead, one pattern for each way smaller cubes can lie beside a cube: into fewer cells, which are tetrahedra, pyramids, prisms and hexahedra, with angles between 12.6 and 157.8 degrees. A cube that touches smaller ones at a corner alone then stays a cube, and cubes that touch at a corner alone may differ in size by more than a factor of two. The report counts the cubes among the hexahedra, as the `.vtk` file has them, and tells their share of the cells and of the volume and the angles of the cells that join them (with `--json`, also how many cubes there are). The octree starts from the cube about the box of the surface; the method is in the theory manual `docs/theory/hierarchical-grid-meshing.md`.

```
pmesh volume case.pmesh.json --cubes -o volume.vtk
```

With cubes inside, the mesh can end at an **outer box** in place of a part about the others: a box that the cubes themselves fill, with their faces as its boundary. No surface mesh is made on it, and nothing but cubes lies along it. The parts lie in the box, and what is outside them is filled. The box is given by two corners and the side of its largest cubes; its far corner is where a whole number of them ends (where it is given, if that is one), and towards the parts the cubes are smaller, as the growth of the volume mesh lets them. A part that was cut at a face of the box (*Cut* in the Geometry step, `pmesh project cut`), as at a plane of symmetry, reaches the box there and is left open: the box closes it. The layers of the volume mesh end on that face, the cubes lie on it beside the part, and what is between comes out on it as triangles. The faces that *Cut and close* closes the cut with lie on the box and are in its way: remove that part (*cap*) first. Elsewhere the parts stay away from the faces of the box, and a part cut at two faces that meet cannot be meshed so yet. In the window, *Outer box* under *Cubes inside* sets it, and the view draws it.

```
pmesh project outer-box case.pmesh.json --min -4,-4,-4 --max 12,4,4 --size 1
pmesh volume case.pmesh.json --cubes -o volume.vtk
pmesh project outer-box case.pmesh.json --none
```

A **size region** makes the volume mesh finer in a place, for example in the wake of a body: a box along the axes, a sphere or a cylinder, with a target edge length. The edges of the volume mesh are at most that long inside it, and at most that length plus the growth of the volume mesh times the distance from it outside; cubes inside are of the largest size of cube that is not above it. A size region is no part: it has no faces in the mesh and no ridges, and the surface mesh is as without it. It need not fit the cubes or reach the surface. In the window, *Size regions* in the Volume step adds, sets and removes them, and the view draws them as lines.

```
pmesh project add-size-cylinder case.pmesh.json --from 0.5,0,0 --to 6,0,0 --radius 0.8 --size 0.05
pmesh project add-size-box      case.pmesh.json --min 1,-1,-1 --max 6,1,1 --size 0.1
pmesh project add-size-sphere   case.pmesh.json --center 0,0,0 --radius 2 --size 0.1
pmesh project list              case.pmesh.json      # the regions with their numbers
pmesh project remove-size-region case.pmesh.json --region 0
```

The input is a closed surface mesh (`.vtk` as written by `pmesh surface`, `.vtp`, `.stl` or `.obj`) or a project file, whose surface mesh is made first, from its settings. Points are added inside at the spacing of the surface, growing away from it at the rate `--growth` up to `--max-size`; a project keeps both (`pmesh project set --volume-max-size --volume-growth`). With several surfaces, the regions an odd number of surfaces away from the outside are filled: the space between an outer box and a body, for example. The mesh is written as `.vtk` with the dihedral angles and the mean ratio of every tetrahedron, the depth of its region and the role of every cell as cell data. The report lists the properties that must hold (surface kept, no inverted tetrahedron, no gap or overlap, regions) and the quality. With `--json` it also gives places to look at (`places`): the middle of the tetrahedron with the smallest dihedral angle, and of the first ten that are inverted.

Parts of the work run on every processor; `--threads` sets how many to use. The mesh is the same whatever the number.

The last step improves the quality: it goes over the tetrahedra with a dihedral angle below 30 degrees, or above 150, the worst first, and mends them by moving, removing, swapping, collapsing and splitting, round after round, up to 30 rounds. `--improve-angle` sets the angle and `--improve-rounds` the rounds; a project keeps them (`pmesh project set --volume-improve-angle --volume-improve-rounds`). A lower angle is faster: the tetrahedra better than it are left as they are. More rounds take longer and can make the worst better. In the window, they are *Dihedral angle below* and *Rounds* under *Improvement* in the Volume step. A mesh that is not good enough can be improved again without making it anew:

```
pmesh volume case.pmesh.json --improve-rounds 10 -o volume.vtk
pmesh improve volume.vtk --project case.pmesh.json --improve-rounds 20 -o better.vtk
```

`pmesh improve` changes only the tetrahedra filled in and the apexes of pyramids; the surface, the layers and a core of cubes stay as they are. It takes the sizes the mesh was made with: from the project given with `--project`, or the same `--max-size` and `--growth` as were given to `pmesh volume`. It needs the role of every cell, which `pmesh volume` writes with the mesh (in a `.vtk` file, the cell data `role`: 0 filled with tetrahedra, 1 layers, 2 core of cubes); a file without it (from an older version, or from another program) is refused. The method is in the theory manual `docs/theory/volume-meshing.md`, 6.2, "品質の改善のかけ直し". In the window, **Improve again** under *Improvement* does the same to the volume mesh there is, with the sizes it was made with, in the background (**Cancel** stops it and leaves the mesh as it was); it is there once the volume mesh is up to date. Changing the angle or the rounds leaves the volume mesh up to date; changing *Max edge length*, *Size gradient* or *Cubes inside* leaves it out of date, as changing the ridges does.

The triangles of the surface are brought into the tetrahedra by swaps and, where these do not suffice, with points added inside; no point is put on the surface. A surface for which this fails is refused with a message. The report gives the number of cells, in all and of each kind (in the window, the result line has the number in all).

Where the surface mesh has quadrilaterals (a `.vtk` file with quadrilateral cells, or a project with patches set to a grid), the volume mesh has a pyramid on each of them, the quadrilateral its base, and tetrahedra from the sides of the pyramids on: the quadrilaterals stay faces of the mesh. The apex of a pyramid lies over the middle of its quadrilateral, at the height at which the sides of a pyramid on a square are regular triangles. Where the region turns at an edge between two quadrilaterals, as at the edges and corners of a box, their pyramids share one apex and the side through the edge if that gives them a better shape. Otherwise a pyramid is lower where the region turns at an edge of its quadrilateral, so that it shares the angle there with the pyramid or the tetrahedra on the other side, and where another face is so close that the pyramids would cut it; faces too close even for low pyramids are reported, and no mesh is made. When the tetrahedra are improved, a bad tetrahedron that nothing else mends may have the apex of a pyramid moved, as long as the pyramids and tetrahedra at it stay valid and get better. The report lists the pyramids, whether every quadrilateral has one, and the angles between their faces; the `.vtk` file has them as pyramid cells after the tetrahedra.

A patch of a project can have *volume layers*: prisms on its triangles and hexahedra on its quadrilaterals, stacked from the patch into the region that is filled, the first of a given height and each higher than the one below by a constant factor.

```
pmesh project patch-layers case.pmesh.json 14,15 --first-height 0.002 --growth 1.2 --layers 8
pmesh project patch-layers case.pmesh.json 14 --remove
pmesh volume case.pmesh.json -o volume.vtk
```

The layers are made first, and the rest of the region is filled from their outer faces, with pyramids on the outer faces that are quadrilaterals. Every patch gets all its layers everywhere. Where they cannot be made as they are set (elements turned inside out, layers that cut each other or another face, a side with nothing to lie on), they are made all the same, and what is wrong is told with its place; the rest of the region is filled only once nothing is wrong. `pmesh layers` makes the layers alone:

```
pmesh layers case.pmesh.json -o layers.vtk     # the prisms and hexahedra, and what is wrong with them
pmesh volume case.pmesh.json -o volume.vtk     # the layers and the rest of the region
```

At a ridge, what is done depends on the layers on the surface along it (`pmesh project layers`, above):

- Where the layers end at a ridge that folds into the region, the patch across it needs layers on the surface along the ridge, with the same first height and growth and at least as many layers. Their quadrilaterals are the side of the volume layers.
- Where the layers end at a ridge that is flat or folds away from the region, beside a patch without layers, the side of the volume layers is left open: it bounds the rest of the region, which is filled up to it. Its faces are as high as the layers and as long as the edges of the surface, so the tetrahedra on them are smaller; `pmesh layers` tells how many sides are left open.
- Where two patches with layers meet at a ridge, they have the same layers, but at a ridge that folds away from the region: there, layers that differ are made each on its own, with their sides left open. Elsewhere, layers that differ would run into each other, which `pmesh layers` tells, with the ridge; the layers are made all the same, and the rest is not filled. A patch that cannot have layers (the region on both sides of it is filled, or on neither, or a face of it has no area) gets none, which is told too. With layers on the surface along the ridge on both of them, a block of hexahedra is made along the ridge, as it is right for a ridge folded into the region. Without, the points of the ridge get one growth curve, as far from both patches, as it is right for a ridge that is flat or folded away from the region. Layers on the surface along a ridge that folds away from the region are not used for the volume layers: the layers on them would turn inside out.

Where two patches with layers meet at a ridge that folds outwards, away from the region, the one shared growth curve leans by half the fold, and the cells along the ridge are skewed and grow wide. A *fan* along the ridge avoids this: the layers on the two patches go straight out of them, and the space between them round the ridge is filled by a fan of so many parts, of prisms and hexahedra.

```
pmesh project fan case.pmesh.json 3 12 --parts 3   # a fan of 3 parts along the ridges 3 and 12
pmesh project fan case.pmesh.json 3 --remove       # no fan along the ridge 3
```

A fan set along a ridge beside a patch without layers is not used, and is no defect. Where fans end at a point, two that meet must have as many parts; of three, two must; of four, those across from each other. A fan may also end at a point with a patch without layers, where the sides of the layers are left open: its end is left open too. The corner between them is filled with hexahedra and prisms, and with pyramids and tetrahedra at a point of the corner where three fans meet. `pmesh layers` lists the ridges that could have a fan, with their fold and the parts that fit the spacing of their grid points, and tells which fans cannot be made, and why. A fan ends only where it goes on into other fans: where a fan that is set cannot end, the list marks as *needed* the fewest ridges with which it can.

The report lists the prisms and hexahedra (and the tetrahedra and pyramids of corners between fans), whether they fit together and with the surface, whether none is turned inside out, and their least scaled Jacobian; the `.vtk` file has them after the tetrahedra and pyramids, with their scaled Jacobian as cell data. A surface mesh read from a file has no patches and so no layers. The method is in the theory manual `docs/theory/layers.md`, chapters 7 and 8.

In the window, the layers are set in the Volume step, under *Volume layers*: click patches in the 3D view (or their rows in the outliner, which mark the patches with layers), tick *Layers on the selected patches* and set the *First height*, *Growth ratio* and *Layers*. *Copy* and *Paste* under them are those of the layers along ridges, with the same values kept: *Paste* gives the values copied to every selected patch. The layers are made again whenever they are set, on the surface mesh as it is, which they leave as it is, and the view shows them at once. The surface mesh is drawn whole, so that every patch can be picked, also once the volume mesh is made. The outliner has a row *Volume layers* beside the surface mesh and the volume mesh, with a dot as they have, red where the layers cannot be made as they are set, whose eye shows the layers alone, and under it a row for every part that has layers: its eye shows the layers on that part, the box beside it cuts them open or shows them whole, and a click on its name selects the layers on that part, as a click on them in the 3D view does: their plane is then the one that *Clip* sets (see the volume mesh below), and **Fit view** turns to them. A click on the layers does not select the patch under them: a patch covered by layers is selected by its row, by a selection rectangle, where the layers are cut open, or with the layers hidden. Selecting patches after that makes the patches what **Fit view** turns to again. The layers on every part have a plane of their own. At the end of *Volume layers*, a *Result* folded to one line tells the least scaled Jacobian of the layers, with a dot as the outliner has; unfolded, it also tells the numbers of prisms and hexahedra and the sides left open. Where the layers cannot be made as they are set, *Messages* lists why and the view marks the places in red; *Set the layers along … sides of ridges*, under the warning, sets the layers on the surface that the sides of the layers need, and generates the surface mesh again. Fans are set in the Volume step too. The 3D view draws on the surface, in thin lines in the blue of ridges, the ridges that have a fan, each with a tag in its middle that tells the number of parts, and, dashed, those that could have one (where the surface folds outwards between two patches with layers). Pointing at one tells its fan, or how far the surface folds along it and the parts of a fan that would fit; a click selects it in place of the patches (Shift or Ctrl adds it or takes it away). *Fan along the selected ridges*, under the settings of the selected patches in *Volume layers*, then gives them a fan of its number of parts or takes their fans away; with no ridge selected, it cannot be ticked. *Set fans along all … ridges that fold outwards* gives every ridge that could have one a fan of the parts that fit. While a fan that is set cannot end, the button is *Set fans along the … ridges that the fans need to end* instead, under the warning in *Messages*, and sets those alone. **Generate** at the top of the panel fills the rest of the region, once nothing is wrong with the layers.

In the window, **Generate** in the Volume step fills the region enclosed by the generated surface mesh, in the background; the panel tells what is being done and how many tetrahedra there are so far, and **Cancel** stops it. The volume mesh is shown clipped along whole cells at a plane: under *Clip* in the bar over the 3D view (folded until it is clicked), *X*, *Y* and *Z* set the plane straight across an axis, *Other side* keeps the other side, the slider sets the place (the coordinate, or the normal and the distance, is shown below it), and *Opacity* lets what lies behind show through. With *Plane in the view*, which is on as the window starts, the plane is drawn in the 3D view, whether *Clip* is unfolded or not, with a stem along its normal: drag the plane or the stem to move it along the normal (seen along the normal, up pushes it away and down pulls it nearer), drag the knob at the end of the stem to tilt it about the foot of the stem, and double-click the knob to keep the other side. A tilted plane sets itself straight along an axis within a few degrees of one, and the stem then takes the color of that axis. Where the plane lies under the pointer, a drag moves it instead of drawing a selection rectangle; untick *Plane in the view* to select patches there. A click on *Volume mesh* in the outliner shows the volume mesh and makes its plane the one that *Clip* sets. With the eye of the surface mesh open in the outliner, the faces of the surface mesh are drawn with it, where their faces lie on each other too; it stays as it is when the volume mesh is made. The axes of the model are drawn in a corner of the 3D view. The color of a tetrahedron tells its smallest dihedral angle (red near 0°, yellow at 30°, green from 70°); pyramids are drawn with the tetrahedra, their bases as quadrilaterals, in the color of the smallest angle between their faces. Prisms and hexahedra of layers are drawn with them, in the color of the angle whose sine is their scaled Jacobian. **File › Export…** saves it as `.vtk`.

### Working on the window with an AI client (MCP)

An AI client that speaks the [Model Context Protocol](https://modelcontextprotocol.io) can work on the window you have open: it sees what you see, reads the numbers of the project, and changes the project, while you watch and take over at any time.

1. Tell the client to start `pmesh-mcp` as an MCP server over standard input and output. In Claude Code:

   ```
   claude mcp add penguinmesh -- /path/to/target/release/pmesh-mcp
   ```

2. In the window, switch on the **AI** button at the right end of the top bar, or start the window with it on:

   ```
   pmesh-gui --mcp case.pmesh.json
   ```

The button shows *AI: on* while the window listens, and *AI: working…* while a line of `act` is being done. The tools the client gets:

| Tool | What it does |
|---|---|
| `state` | The state of the window in brief: the project, the step shown, whether the meshes are there and up to date, what is selected, the messages shown |
| `query` | The values of the parts, ridges, grid points on the ridges, patches, layers, meshes or borders, as `pmesh ... --json` prints them, with the places of the worst element and of what is wrong (folds, elements turned inside out) |
| `screenshot` | A picture of the window, or of the 3D view alone |
| `pick` | What is at a pixel of that picture, or at several pixels at once: the part, the patch, the position, the point, the mesh edge and the ridge there |
| `show` | Changes what is looked at: the step, the selection, the camera, what is drawn, the eyes of patches and layers, the plane the volume mesh or the layers are cut open at, the opacity of the cells, and the planes the view of the parts is cut at |
| `actions` | Lists the lines `act` takes |
| `act` | Does actions on the project, one line each, in the words of the log of the session (`segment-size 0.04`, `ridge-segments 3,4 12`, `generate-surface 0.2 0.25 0.5`) |
| `line` | Finds the points for a new ridge, as the **Draw** and **Extend** tools do: a path through given points or positions, or the line through a mesh edge. `act` with `add-ridge` makes them a ridge |
| `geometry` | The surface of all parts in numbers, points and triangles, all of it or what lies in a box or belongs to a part, for finding by computation where a ridge should run. A long answer is for a program of the AI client to ask for and read |
| `stop` | Stops the surface mesh or the volume mesh being generated, as **Cancel** in the window does |

- Every line `act` does is a step you can undo, and is written to the log of the session, after a comment that it came over the AI connection. Generating a mesh is waited for; **Cancel** in the window or the tool `stop` stops it. A client that gives up waiting for an answer does not stop it: the mesh is generated to its end, and the client can look at it afterwards.
- The client cannot open, save or export files: that stays with you.
- The window listens on this computer only (127.0.0.1), on a port the system chooses, and takes a connection only with a token it makes anew every time the connection is switched on. The port and the token are written to a file that only you can read (`$XDG_RUNTIME_DIR/penguinmesh/`), where `pmesh-mcp` finds them. The file goes when the connection is switched off or the window is closed.
- With more than one window listening, start the server for one of them: `pmesh-mcp --window PID`, with the number of the process of the window.

`pmesh-mcp` answers the revisions 2025-11-25 and 2026-07-28 of the protocol. What is exchanged is laid down in [docs/mcp-interface.md](docs/mcp-interface.md) (in Japanese).

## Documentation

The design documents are in Japanese for now.

- [VISION](docs/VISION.md): goals and principles
- [Theory guide: surface meshing](docs/theory/surface-meshing.md): the theory and algorithms the meshing code follows
- [Theory guide: surface meshing with quadrilaterals](docs/theory/quad-surface-meshing.md): structured grids of quadrilaterals on patches
- [Theory guide: layers](docs/theory/layers.md): layers along ridges on the surface, and layers of prisms and hexahedra in the volume mesh
- [Theory guide: volume meshing with a hierarchical grid](docs/theory/hierarchical-grid-meshing.md): a core of cubes of several sizes inside the surface mesh and the layers, which stay as they are
- [ARCHITECTURE](docs/ARCHITECTURE.md): design
- [MCP interface](docs/mcp-interface.md): what `pmesh-mcp` and the window exchange, and the tools an AI client gets
- [ROADMAP](docs/ROADMAP.md): milestones
- [CONTRIBUTING](CONTRIBUTING.md): commit, versioning and branch rules

## License

Licensed under either of [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option.
