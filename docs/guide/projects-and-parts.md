# Projects and parts

A project (`.pmesh.json`) is a list of parts. A part is a surface imported from a file or a box or sphere made in the program, for example as the outer boundary of the region to mesh around a body. Surfaces are read from `.stl`, `.obj`, `.vtk` (legacy VTK) and `.vtp` (VTK XML PolyData, with its numbers as text, as base64 or as raw appended data, also compressed with zlib) files. In a `.stl` or `.obj` file, points with the same coordinates are one point, and a triangle with two of its corners at one point, which is a line and no face, is left out. A `.vtk` file may also be a volume mesh (of tetrahedra, pyramids, prisms and hexahedra): its surface is the part, the faces that belong to one cell only, facing out; quadrilateral faces stay quadrilaterals, and a patch kept as it is (`keep`, below) keeps them. A file is read once, when it is imported: the project keeps the surface in its geometry file (`case.pmesh.geom` next to `case.pmesh.json`, binary), so the file can be moved or changed afterwards, and a volume mesh is not read again for its surface. The project file itself stays text: the parts, their ridges and the settings, with where each imported part came from. Move the two files together. Every command that takes a surface file also takes a project, and then works on all its parts together.

The penguin of the recording in the README is written by `python3 samples/make_penguin.py samples/penguin.stl` (it needs NumPy).

In the window, the **Outliner** lists the parts and the generated meshes. The window starts with a project without parts, as **File › New** makes one. Parts are added in the Geometry step, with **Add**: **Files…** (or dropping files on the window) adds surface files as parts; **Box**, **Sphere** and **UV sphere** add a shape of size 1 about the origin (a box from -0.5 to 0.5, a sphere of radius 0.5), whose dimensions can be changed, for example into an outer boundary around the other parts. A sphere is made of triangles of about one size; a UV sphere has meridians around the z axis and bands from pole to pole, in numbers that can be set (`pmesh project add-uv-sphere`). The new part is not selected, so that the parts inside it are not drawn faded. The settings of the part selected in the outliner, or by a click on it in the view, are shown there too; the selected part keeps its colors, and the others are drawn faded toward gray. A part is removed with **Remove** there, from the menu that a right-click on its row opens, or, in the Geometry step, with the Delete key; Undo brings it back. Faces of an imported part can be removed too: with the tool *Pick connected faces* in the strip over the 3D view in the Geometry step, a click selects the face under the pointer and every face connected to it across shared edges (Shift adds to the selection), and **Remove faces** or the Delete key removes them. Ridges whose edges are all left stay, with their settings; the others go (`pmesh project remove-faces case.pmesh.json --connected body:12`, the faces connected to triangle 12 of the part `body`). A part can be hidden or made see-through; hidden parts are meshed all the same. A part can have a **mesh size** of its own, the target edge length on its ridges and in its faces; a new box or sphere gets one of a fifteenth of its size, so that an outer boundary comes out much coarser than the body. An imported part keeps the name of the file it came from: **Restore** reads it again from that file, in place of the surface the project keeps, so that what was cut off, removed or turned over is back. The part then is as when it was imported, without ridges and settings of patches; its name, sizes and transform stay. A part whose file is not there any more is refused, as is one that was not read from a file, such as a box that was cut (`pmesh project restore case.pmesh.json body`). In the outliner, a part opens to show its ridges and the faces between them; clicking a ridge there selects it in the Ridges step.

A part can be placed with **Scale**, **Mirror**, **Rotate** and **Move** under its settings: it is scaled, then rotated about the x, y and z axes, then moved, all about the origin. The surface is not changed; the project keeps the transform, and the ridges and patch settings stay with the part. Mesh sizes are not scaled with it: they are meant for the part as placed. **Duplicate** adds a copy of the part with its ridges and settings, at the same place, to be moved from there (`pmesh project transform` and `pmesh project duplicate`).

Parts whose borders lie on each other are joined there, and stay parts: where border edges of different parts (edges with one triangle of their part) have both ends at exactly the same places, the ends are one point of the surface that is meshed, so that a part and a face that closes it, or a part and its mirror image, enclose one region. No tolerance is used; parts that only touch in points, or nearly, stay apart, and the open edges are reported. The joined edges bound the patches, so that every patch lies on one part and keeps its settings, and have a ridge, as every border of a part that has ridges. A ridge along joined edges is kept by the first of the parts in the list; where both parts have one, that of the first stays. `pmesh info case.pmesh.json` tells along how many edges parts are joined (*Joined edges* under *Surface* in the Geometry step).

Parts can be cut at planes, for example to mesh half or a quarter of a shape that is the same on both sides, so that settings need to be made once. Under **Cut** in the Geometry step, switch on a plane across X, Y or Z, or several, and give each its coordinate and the side that stays. The view is cut there at once, and follows as the coordinate is dragged, while the parts stay whole: they can still be moved, resized and added to, as boxes and spheres can. The planes are drawn in the view, each with a stem that points to the side that goes. The view is cut in the Geometry step only; the other steps show the parts as they are.

**Cut and close** then cuts the parts: at every plane that is on, one after the other, every part is left with what lies on the side that stays, and the borders in the plane are closed with faces, added as a part (*cap*). Triangles that a plane passes through are cut along it, and the border this leaves has exactly the coordinate of the plane. A part that is cut is kept as it is placed, without its transform, and a box or sphere becomes a surface; ridges are left as far as their edges are, and a part with nothing on the side that stays is removed. At a second plane the faces that closed the first are cut with the parts. All of it is one step to undo.

A point is on a side of a plane or in it as its coordinate compares with that of the plane, without a tolerance. Points that belong on the plane and lie beside it by the rounding of a file would be cut apart from it, and leave triangles without area, or nearly, along the border. **Snap** (`--snap`) is the distance within which points are moved onto a plane, straight across, before the parts are cut; 0, which it is unless set, moves none. A cut tells how near the nearest point beside the plane lies, and one that would leave triangles without area, or make points that the coordinates cannot tell from points beside the plane, is refused. A part that came in already cut, with a border that lies beside the plane, is put onto it in the same way.

**Borders** lists the borders of the surface of all parts: the edges with one triangle that hang together, as around a hole. They are drawn in the view, those chosen in the list brighter. **Close chosen** and **Close all … borders that lie in planes** close borders with faces, which are added as a part of their own (*cap*), joined to the parts it closes; its name is the name of that boundary. Only borders that lie in a plane across an axis can be closed, as a cut leaves them. The borders in one plane are closed together: what lies inside an odd number of them is filled, so that the border of a body inside the border of an outer boundary stays a hole in the face. The faces go around the outermost borders as the surface there asks; a body inside that is turned to its own outside faces the other way, and its faces are turned over, so that the parts and the face that closes them face one way all around the region. No points are added.

```
pmesh project cut     case.pmesh.json --axis y --at 0 --keep above
pmesh project borders case.pmesh.json
pmesh project fill    case.pmesh.json --name symmetry
```

The **Knife** of the Geometry step (in the strip of tools over the 3D view) cuts a line into the surface of a part without taking anything away: the triangles along the line are split, so that the part gets points on the line, joined by edges. It is for ridges that run where the surface has no points: after a line is cut, the Draw tool of the Ridges step can lay a ridge through its points. A drag in the view draws the line, from anywhere to anywhere: it may begin and end beside the part, and is cut wherever the part is seen under it, out to the border of the surface or to the edge where the surface turns away from the eye. A line drawn by hand is cut as the few straight pieces that follow it; with Shift it is one straight piece from where the drag began, and with *X*, *Y* or *Z* (or the keys in the view) one straight piece along that axis as the view shows it. Points are made only where the line crosses edges of the surface, where it turns, and where it begins or ends on the part; there it begins or ends at a point or an edge of the surface if the pointer is close to one. With *Cut through* (or the key *C* in the view), the line is cut into all of the part under it, into the faces behind those that are seen as well: a line drawn across a blade goes all around it, as the section of the blade in the plane of the line and the eye. With a distance in *Snap* beside it, a point of the part that lies that far from the line or nearer is taken to be on it, and the line goes through the point; without it, a line that passes a point closely leaves triangles almost without area between the two. Esc drops the line while it is drawn. The line is cut into one part, the first it is seen over; where another part hides that one, the line stops and goes on behind it. The shape stays exactly as it is, and ridges and the settings of patches stay with it; like a part that is cut at a plane, a part that got a line is kept as it is placed, without its transform.

```
pmesh project knife case.pmesh.json --part wing --through 0.2,0.3,1 --through 0.9,0.6,1 --along 0,0,-1
pmesh project knife case.pmesh.json --part wing --through -1,0.3,1 --through 2,0.6,1 --from 0.5,0.5,9
pmesh project knife case.pmesh.json --part wing --through -1,0.3,1 --through 2,0.6,1 --from 0.5,0.5,9 --cut-through
```

A place is a position or the number of a point of the part. With `--from`, the line is drawn over the part as it is seen from that position, straight from each place to the next, and the places may lie beside the part, as in the window; `--steps` tells how many looks are taken along each piece to find where the part is seen. With `--along`, the places are put on the nearest place of the surface, and between two of them the line follows the surface in the plane through both that holds the direction. The numbers of the points along the line are printed as `pmesh project add-ridge --through` takes them; with `--shortest` the ridge is exactly that line, and without it `add-ridge` looks for a path that keeps to the creases between every two of the points, which can leave the line. With `--snap DISTANCE` (with `--along`, or with `--from` and `--cut-through`), a point of the part closer to the line than the distance is taken to be on it, and the line goes through the point; a place closer to a point than the distance is that point, and else one closer to an edge is on the edge. Without it, a line that passes a point closely leaves triangles almost without area between the two, and a surface mesh with a ridge along such a line can be refused. A distance near the precision of the coordinates in the file of the part is enough.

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

## Inspecting and converting a surface file

```
# Inspect a surface: holes, non-manifold edges, inconsistent orientation, triangle quality
pmesh info samples/box_cylinder.stl
pmesh info samples/box_cylinder.stl --json

# Convert for ParaView, with per-triangle quality as cell data
pmesh convert samples/box_cylinder.stl out.vtk
```
