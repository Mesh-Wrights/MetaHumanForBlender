# Photo Match

*Part of the [MetaHuman for Blender guide](HOW_TO_USE.md). Previous: [Joints Matching](joints-matching.md). Next: [Body Shape](body-shape.md).*

**Photo Match** lines up a camera with each photo of a real person, so you can sculpt their likeness
on the head through it. You click a few points on a photo, such as the eye corners, the tip of the
nose and the mouth corners. The add-on works out where the camera stood and which lens it had, and
makes a camera for that photo. You then look through it, fade the photo over the head, and sculpt
the head until it matches.

Only use photos you have the right to use. The points are placed by hand: there is no face
recognition, and the photos never leave your computer.

**Open it:** in the 3D Viewport press <kbd>N</kbd>, open the **MetaHuman** tab and expand
**Photo Match**, or use the **MetaHuman** menu in the top bar → **Photo Match**.

## Match a photo, step by step

1. **Pick the head** in the **Head** field: the character's `head_lod0_mesh`. Left empty, Photo
   Match uses the Expression Editor's head, or the active object if it is a head's LOD 0.
2. **Click Add Photo** and pick a photo: from the front, the side or three-quarter. A camera named
   `Photo <file name>` is made for it, in the **Photo Match** collection, with the photo as its
   background image. The viewport looks through it, and the render size becomes the photo's.
3. **Click Place Points.** The bottom of the viewport names the point to click, and you click it on
   the photo:
   - The eye corners, the tip of the nose, the mouth corners and the chin come first, then the
     bridge and the base of the nose, its wings, the ears and the nostrils.
   - **Left and right are the person's own:** in a photo from the front, their left eye is on the
     right of the photo.
   - Skip a point the photo doesn't show with <kbd>→</kbd>, go back with <kbd>←</kbd>, and remove
     the current point with <kbd>Delete</kbd>. You can zoom and pan the view while you place
     them (mouse wheel, <kbd>Shift</kbd> + middle mouse).
   - From the fifth point on, the camera is worked out again after each click: the head moves to
     where the photo shows it. Pink lines join each point you clicked to where the head has it,
     and an orange circle shows about where the next point goes.
   - Press <kbd>Enter</kbd> or <kbd>Esc</kbd> to finish.
4. **Read the fit** in the panel, next to the photo's name, and on the status line: how many pixels
   the head's points are off from your clicks on average, the worst one, and the lens. A few pixels
   is a good fit for a head that isn't the person's yet.
5. **Fade the photo:** **Opacity** fades it over the head. The menu next to it puts the photo in
   front of the head or behind it.
6. **Sculpt the head** through the camera, in the [Neutral Pose](neutral-pose.md) tab of the
   Expression Editor (or with **Sculpt Expression** in [Expression Poses](expression-poses.md), for
   a photo of a smile or a frown). Then click **Solve Camera** again: the closer the head is to the
   person, the better the camera fits.
7. **Add the other photos** the same way. Click a photo's name in the list to look through its
   camera.

## The lens

**Solve Lens** (the default) works out the focal length from the points, as a 35 mm equivalent
(the camera's sensor is 36 mm wide along the photo's longer side). It needs at least 5 points.
A photo cropped around its middle is fine: only its focal length changes.

Some photos say little about the lens: from the front, from far away, or with all the points
nearly in one plane. The status line then says so. Add points further back, such as the ears, or
choose **Keep Lens** and type the focal length you know in the field next to it. With
**Keep Lens**, 4 points are enough.

## From a script

`photo_match` is in `bl_ext.user_default.mfb.blender` (or `mfb.blender`):

- `photo_match.add_photo(bpy.context, "C:/photos/front.jpg", head)` makes the camera and returns
  it.
- `photo_match.set_points(camera, {"nose_tip": (812.0, 640.5), ...})` places the points, in
  pixels from the photo's top-left corner, with the keys below. It replaces the points placed
  before, and drops the last fit. A key that isn't in the table, or a point that isn't two
  finite numbers, raises `ValueError`; nothing changes then.
- `bpy.ops.mfb.photo_solve()` solves the scene camera's photo, and `photo_match.switch(bpy.context,
  camera)` looks through another.

The points are stored on the camera as `mfb_photo_points`, the last fit as `mfb_photo_fit`
(`error_px`, `worst_px`, `worst`, `points`, `lens_mm`, `lens`, `lens_spread`). Each point is a
vertex of the head's LOD 0; every MetaHuman head numbers them the same way.

| Key | Where | Vertex |
|---|---|---|
| `eye_out_r` | Right eye: outer corner | 14748 |
| `eye_in_r` | Right eye: inner corner | 13747 |
| `eye_in_l` | Left eye: inner corner | 7768 |
| `eye_out_l` | Left eye: outer corner | 8769 |
| `nose_tip` | Tip of the nose | 17088 |
| `mouth_r` | Mouth: right corner | 37 |
| `mouth_l` | Mouth: left corner | 3108 |
| `chin` | Front of the chin | 17441 |
| `nose_bridge` | Bridge of the nose, between the eyes | 2941 |
| `nose_base` | Base of the nose, where it meets the upper lip | 17148 |
| `wing_r` | Right wing of the nose: widest point | 17467 |
| `wing_l` | Left wing of the nose: widest point | 11423 |
| `ear_top_r` | Right ear: top | 18867 |
| `ear_back_r` | Right ear: rearmost point | 1058 |
| `ear_lobe_r` | Right ear: bottom of the lobe | 19660 |
| `ear_top_l` | Left ear: top | 21880 |
| `ear_back_l` | Left ear: rearmost point | 4129 |
| `ear_lobe_l` | Left ear: bottom of the lobe | 22673 |
| `nostril_front_r` | Right nostril: front of its rim | 13154 |
| `nostril_back_r` | Right nostril: back of its rim | 13144 |
| `nostril_front_l` | Left nostril: front of its rim | 7179 |
| `nostril_back_l` | Left nostril: back of its rim | 7169 |

## If something doesn't work

- **"Pick the head in Photo Match first".** Pick the head's LOD 0 mesh in the **Head** field
  (step 1).
- **"… isn't a MetaHuman head's LOD 0".** The mesh in the **Head** field has another number of
  vertices. Pick `head_lod0_mesh`, not a lower LOD or another mesh.
- **"Place at least 5 points".** The camera needs 5 points to work out the lens too, or 4 with
  **Keep Lens**.
- **"The points lie on one line".** Add points off that line, such as an eye corner and the chin.
- **"The points don't fit the head well".** A point is on the wrong feature, or left and right are
  swapped: they are the person's own. Place the points again where the fit lines are long.
- **The photo shows sideways.** Blender doesn't turn a photo by the orientation the phone saved
  with it. Turn the photo in an image editor, save it, and add it again.
- **The photo is moved in its camera.** The points are placed on the photo as it fills the camera
  frame. In the camera's **Background Images**, set **Offset** to 0, **Rotation** to 0, **Scale**
  to 1, the frame method to **Fit**, and **Flip** off.
- **The head doesn't line up after you changed the render size.** Click the photo's name in the
  list: it gives the render the photo's size again.
- **"A modifier of … changes its vertices".** Turn off Subdivision and the like in the viewport
  while you solve.
- **Place Points does nothing when you click.** Look through the photo's camera
  (<kbd>Numpad 0</kbd>), and click inside the photo.
