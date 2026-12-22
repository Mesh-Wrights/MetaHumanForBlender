# Runs every test suite and prints one line per suite: passed / failed. The last lines name the suites that failed: a
# failed check, an exit code, or no check that passed (a crash). Exits 1 if there are any.
# Usage: powershell -File tests\run_all_tests.ps1
$ErrorActionPreference = "Continue"
$root = Split-Path $PSScriptRoot -Parent
Set-Location $root
$blender = "C:\Program Files\Blender Foundation\Blender 5.3\blender.exe"
$py = "C:\Users\Ken\AppData\Local\Programs\Python\Python312\python.exe"
$arch = "C:\Program Files\Epic Games\UE_5.7\Engine\Plugins\MetaHuman\MetaHumanCoreTechLib\Content\ArchetypeDNA"
$ref = "$root\_reference"
$tmpl = (Get-ChildItem $ref -Recurse -Filter template.dna -ErrorAction SilentlyContinue |
    Where-Object { $_.FullName -like "*mh_expression_editor*\MH.6\*" } | Select-Object -First 1).FullName
$masks = (Get-ChildItem $ref -Recurse -Directory -Filter masks -ErrorAction SilentlyContinue |
    Where-Object { $_.FullName -like "*mh_character_assembler*\assets\shared\masks" } | Select-Object -First 1).FullName
$out = "$root\tests\out"
# The archetype's SKM_Face.dna and SKM_Body.dna as Unreal exports them with the MetaHuman-compatible axes
# (Left, Down, Front), saved as _reference\left_handed\SKM_Face_left.dna and SKM_Body_left.dna (optional)
$leftFace, $leftBody = "$ref\left_handed\SKM_Face_left.dna", "$ref\left_handed\SKM_Body_left.dna"
$leftPairs, $leftFiles = @(), @()
if ((Test-Path $leftFace) -and (Test-Path $leftBody)) {
    $leftPairs = @("--pair", $leftFace, "$arch\SKM_Face.dna", "--pair", $leftBody, "$arch\SKM_Body.dna")
    $leftFiles = @($leftFace, $leftBody)
}
# the same exported with Unreal's Default axes (Left, Front, Up; rotation signs -, -, +): SKM_Face_default.dna and
# SKM_Body_default.dna (optional)
$defFace, $defBody = "$ref\left_handed\SKM_Face_default.dna", "$ref\left_handed\SKM_Body_default.dna"
if ((Test-Path $defFace) -and (Test-Path $defBody)) {
    $leftPairs += @("--pair", $defFace, "$arch\SKM_Face.dna", "--pair", $defBody, "$arch\SKM_Body.dna")
    $leftFiles += @($defFace, $defBody)
}
# Unreal's per-region wrinkle masks, from a UE 5.7 DCC export of any MetaHuman in tests/out/doc_metahuman
# (optional: the check runs without them)
$ueMasks = Get-ChildItem "$out\doc_metahuman" -Recurse -Directory -Filter masks -ErrorAction SilentlyContinue |
    Where-Object { $_.FullName -like "*\SourceAssets\masks" } | Select-Object -First 1 -ExpandProperty FullName

$suites, $failed = 0, @()
function Run-Suite($name, [scriptblock]$cmd) {
    $global:LASTEXITCODE = 0
    $o = & $cmd 2>&1 | Out-String
    $code = $global:LASTEXITCODE
    $pass = ([regex]::Matches($o, "\[PASS\]")).Count
    $fail = ([regex]::Matches($o, "\[FAIL\]|Traceback")).Count
    "{0,-28} {1,3} passed  {2,3} failed" -f $name, $pass, $fail
    $script:suites++
    # a suite may print the Traceback of an error it makes on purpose: only its checks and its exit code count
    if ($code -or -not $pass -or $o.Contains("[FAIL]")) { $script:failed += "$name (exit code $code)" }
    if ($fail) { ($o -split "`n" | Select-String "FAIL|Traceback|Error" | Select-Object -First 5) -join "`n" }
}

Run-Suite "DNA round trip" { & $py tests\dna_roundtrip.py "$arch\SKM_Face.dna" "$arch\SKM_Body.dna" $tmpl }
Run-Suite "Left-handed DNA" { & $py tests\dna_handedness_test.py "$arch\SKM_Face.dna" "$arch\SKM_Body.dna" @leftPairs }
Run-Suite "DNA editing" { & $py tests\dna_edit_test.py "$arch\SKM_Body.dna" }
Run-Suite "Wrinkle masks" { if ($ueMasks) { & $py tests\check_wrinkle_masks.py $tmpl $masks $ueMasks } else { & $py tests\check_wrinkle_masks.py $tmpl $masks } }
Run-Suite "Expression maths" { & $py tests\expression_core_test.py $tmpl }
Run-Suite "Keep Combinations" { & $py tests\keep_combinations_test.py $tmpl }
Run-Suite "Face features (Blender)" { & $blender -b --factory-startup --python tests\blender_face_features_test.py -- $tmpl }
Run-Suite "Character library (Blender)" { & $blender -b --factory-startup --python tests\blender_library_test.py -- $arch "$out\library_test" }
Run-Suite "Body rig (Blender)" { & $blender -b --factory-startup --python tests\blender_body_rig_test.py -- $arch "$out\body_rig" }
Run-Suite "Body Animation Controls layout" { & $py tests\body_controls_core_test.py }
Run-Suite "Body Animation Controls (Blender)" { & $blender -b --factory-startup --python-exit-code 1 --python tests\blender_body_controls_test.py -- $arch "$out\body_controls" }
Run-Suite "Face Rig LOD (Blender)" { & $blender -b --factory-startup --python tests\blender_rig_lod_test.py -- $arch }
Run-Suite "Pose Editor (Blender)" { & $blender -b --factory-startup --python tests\blender_pose_test.py -- $arch "$out\pose" }
Run-Suite "Hand Corrective Poses maths" { & $py tests\hand_correctives_core_test.py "$arch\SKM_Body.dna" }
Run-Suite "Hand Corrective Poses (Blender)" { & $blender -b --factory-startup --python-exit-code 1 --python tests\blender_hand_correctives_test.py -- $arch "$out\hand_correctives" }
Run-Suite "Expression Ed. (Blender)" { & $blender -b --factory-startup --python tests\blender_expression_test.py -- $tmpl "$out\expr" }
Run-Suite "Mirror maths" { & $py tests\mirror_core_test.py $tmpl }
Run-Suite "Mirror Expression (Blender)" { & $blender -b --factory-startup --python tests\blender_mirror_test.py -- $tmpl "$out\mirror" }
Run-Suite "Keep My Edits maths" { & $py tests\keep_edits_core_test.py $tmpl "$out\keep_edits_core" "$arch\SKM_Body.dna" }
Run-Suite "Keep My Edits (Blender)" { & $blender -b --factory-startup --python tests\blender_keep_edits_test.py -- $tmpl "$out\keep_edits" $arch }
Run-Suite "Transfer maths" { & $py tests\transfer_core_test.py $tmpl }
Run-Suite "Expression Transfer (Blender)" { & $blender -b --factory-startup --python tests\blender_transfer_test.py -- $tmpl "$out\transfer" }
Run-Suite "Edit Layers (Blender)" { & $blender -b --factory-startup --python tests\blender_edit_layers_test.py -- $tmpl "$out\edit_layers" }
Run-Suite "Sculpt owner (Blender)" { & $blender -b --factory-startup --python tests\blender_sculpt_owner_test.py -- $tmpl "$out\sculpt_owner" }
Run-Suite "Apply from mesh (Blender)" { & $blender -b --factory-startup --python tests\blender_apply_mesh_test.py -- $tmpl "$out\apply_mesh" "$arch\SKM_Body.dna" }
Run-Suite "Vertex order" { & $py tests\topology_core_test.py $tmpl "$arch\SKM_Face.dna" }
Run-Suite "Normals" { & $py tests\normals_core_test.py $tmpl }
Run-Suite "Head normals (Blender)" { & $blender -b --factory-startup --python tests\blender_normals_test.py -- $tmpl "$out\normals" "$arch\SKM_Body.dna" }
Run-Suite "Neck seam (Blender)" { & $blender -b --factory-startup --python tests\blender_neck_seam_test.py -- "$arch\SKM_Face.dna" "$arch\SKM_Body.dna" "$out\neck_seam" }
Run-Suite "Body Shape maths" { & $py tests\body_core_test.py "$arch\SKM_Body.dna" }
Run-Suite "Body Shape (Blender)" { & $blender -b --factory-startup --python tests\blender_body_shape_test.py -- "$arch\SKM_Face.dna" "$arch\SKM_Body.dna" "$out\body_shape" }
Run-Suite "Grip a Prop maths" { & $py tests\grip_core_test.py }
Run-Suite "Grip a Prop (Blender)" { & $blender -b --factory-startup --python tests\blender_grip_test.py -- $arch "$out\grip" }
Run-Suite "Hand Shape maths" { & $py tests\hand_shape_core_test.py "$arch\SKM_Body.dna" }
Run-Suite "Hand Shape (Blender)" { & $blender -b --factory-startup --python tests\blender_hand_shape_test.py -- "$arch" "$out\hand_shape" }
Run-Suite "Hand Detail maths" { & $py tests\hand_detail_core_test.py }
Run-Suite "Hand Detail (Blender)" { & $blender -b --factory-startup --python-exit-code 1 --python tests\blender_hand_detail_test.py -- $arch "$out\hand_detail" }
Run-Suite "Retarget maths" { & $py tests\retarget_core_test.py "$arch\SKM_Body.dna" }
Run-Suite "Body Motion Retarget (Blender)" { & $blender -b --factory-startup --python-exit-code 1 --python tests\blender_retarget_test.py -- $arch "$out\retarget" }
Run-Suite "Finger Controls maths" { & $py tests\fingers_core_test.py "$arch\SKM_Body.dna" }
Run-Suite "Finger Controls (Blender)" { & $blender -b --factory-startup --python-exit-code 1 --python tests\blender_fingers_test.py -- $arch "$out\fingers" }
Run-Suite "Hand Pose maths" { & $py tests\hand_pose_core_test.py }
Run-Suite "Hand Poses (Blender)" { & $blender -b --factory-startup --python-exit-code 1 --python tests\blender_hand_pose_test.py -- $arch "$out\hand_pose" }
Run-Suite "Fit Report maths" { & $py tests\fit_core_test.py $tmpl "$arch\SKM_Face.dna" }
Run-Suite "Fit Report (Blender)" { & $blender -b --factory-startup --python tests\blender_fit_report_test.py -- $tmpl "$out\fit_report" }
Run-Suite "Character Blend maths" { & $py tests\blend_core_test.py "$arch\SKM_Face.dna" $tmpl }
Run-Suite "Character Blend (Blender)" { & $blender -b --factory-startup --python tests\blender_blend_test.py -- "$arch\SKM_Face.dna" $tmpl "$out\blend" "$arch\SKM_Body.dna" }
Run-Suite "Wrap maths" { & $py tests\wrap_core_test.py "$arch\SKM_Face.dna" $tmpl }
Run-Suite "Wrap any topology (Blender)" { & $blender -b --factory-startup --python tests\blender_wrap_test.py -- $tmpl "$out\wrap" "$arch\SKM_Face.dna" "$arch\SKM_Body.dna" }
Run-Suite "Eyes and Mouth Fit maths" { & $py tests\eye_mouth_fit_core_test.py $tmpl }
Run-Suite "Eyes and Mouth Fit (Blender)" { & $blender -b --factory-startup --python tests\blender_eye_mouth_fit_test.py -- $tmpl "$out\eye_mouth_fit" }
Run-Suite "Transfer Texture maths" { & $py tests\texture_core_test.py }
Run-Suite "Transfer Texture (Blender)" { & $blender -b --factory-startup --python tests\blender_texture_transfer_test.py -- "$arch\SKM_Face.dna" "$out\texture_transfer" }
Run-Suite "Neck Seam Match maths" { & $py tests\neck_match_core_test.py }
Run-Suite "Neck Seam Match (Blender)" { & $blender -b --factory-startup --python tests\blender_neck_match_test.py -- "$arch\SKM_Face.dna" "$arch\SKM_Body.dna" "$out\neck_match" }
Run-Suite "Photo Match maths" { & $py tests\photo_match_core_test.py }
Run-Suite "Photo Match (Blender)" { & $blender -b --factory-startup --python-exit-code 1 --python tests\blender_photo_match_test.py -- "$arch\SKM_Face.dna" "$out\photo_match" }
# opens a Blender window (a display is needed, so not in CI)
Run-Suite "Photo Match Place Points (window)" { & $blender --factory-startup --enable-event-simulate --python tests\blender_photo_match_window_test.py -- "$arch\SKM_Face.dna" "$out\photo_match_window" }
Run-Suite "Wrinkle Map Baker maths" { & $py tests\wrinkles_core_test.py }
Run-Suite "Wrinkle Map Baker (Blender)" { & $blender -b --factory-startup --python tests\blender_wrinkle_baker_test.py -- "$arch\SKM_Face.dna" "$out\wrinkle_baker" }
Run-Suite "Working DNA (Blender)" { & $blender -b --factory-startup --python tests\blender_working_dna_test.py -- "$arch\SKM_Face.dna" $tmpl "$out\working_dna" }
Run-Suite "Working copy (Blender)" { & $blender -b --factory-startup --python tests\blender_working_copy_test.py -- "$arch\SKM_Face.dna" $tmpl "$out\working_copy" }
Run-Suite "Undo and the DNA (Blender)" { & $blender -b --factory-startup --python tests\blender_undo_dna_test.py -- $tmpl "$out\undo_dna" }
Run-Suite "DNA History folder" { & $py tests\history_core_test.py }
Run-Suite "DNA History (Blender)" { & $blender -b --factory-startup --python tests\blender_history_test.py -- $tmpl $arch "$out\history" }
Run-Suite "Centimetres (Blender)" { & $blender -b --factory-startup --python tests\blender_units_test.py -- $tmpl "$out\units" }
Run-Suite "Metre DNA (Blender)" { & $blender -b --factory-startup --python tests\blender_metre_dna_test.py -- $tmpl "$out\metre_dna" "$arch\SKM_Body.dna" }
Run-Suite "Face board units (Blender)" { & $blender -b --factory-startup --python tests\blender_faceboard_units_test.py -- $tmpl }
Run-Suite "LOD reach" { & $py tests\lod_reach_test.py $tmpl }
Run-Suite "Game LOD preview (Blender)" { & $blender -b --factory-startup --python tests\blender_game_lod_test.py -- $tmpl "$out\game_lod" }
Run-Suite "Body Game LOD maths" { & $py tests\body_lod_core_test.py }
Run-Suite "Body Game LOD (Blender)" { & $blender -b --factory-startup --python tests\blender_body_lod_test.py -- $arch "$out\body_lod" }
Run-Suite "Groom Exporter (Blender)" { & $blender -b --factory-startup --python tests\blender_groom_test.py -- "$out\groom" }
Run-Suite "Hat Hair maths" { & $py tests\hat_hair_core_test.py }
Run-Suite "Hat Hair (Blender)" { & $blender -b --factory-startup --python-exit-code 1 --python tests\blender_hat_hair_test.py -- "$out\hat_hair" }
Run-Suite "Eyelash Maker maths" { & $py tests\eyelash_core_test.py }
Run-Suite "Eyelash Maker (Blender)" { & $blender -b --factory-startup --python-exit-code 1 --python tests\blender_eyelash_test.py -- $arch "$out\eyelash" }
Run-Suite "Physics Guides maths" { & $py tests\groom_guides_core_test.py }
Run-Suite "Physics Guides (Blender)" { & $blender -b --factory-startup --python-exit-code 1 --python tests\blender_groom_guides_test.py -- "$out\groom_guides" }
Run-Suite "Hair Cards maths" { & $py tests\hair_cards_core_test.py }
Run-Suite "Hair Cards (Blender)" { & $blender -b --factory-startup --python-exit-code 1 --python tests\blender_hair_cards_test.py -- "$out\hair_cards" $arch }
Run-Suite "Groom Check rules" { & $py tests\groom_check_core_test.py }
Run-Suite "Groom Check (Blender)" { & $blender -b --factory-startup --python-exit-code 1 --python tests\blender_groom_check_test.py -- "$out\groom_check" $arch }
Run-Suite "Grow Hair maths" { & $py tests\hair_regions_core_test.py }
Run-Suite "Grow Hair (Blender)" { & $blender -b --factory-startup --python-exit-code 1 --python tests\blender_grow_hair_test.py -- $arch "$out\grow_hair" }
Run-Suite "Preferences (Blender)" { & $blender -b --factory-startup --python-exit-code 1 --python tests\blender_prefs_test.py }
Run-Suite "Strand Look maths" { & $py tests\strand_look_core_test.py }
Run-Suite "Strand Look (Blender)" { & $blender -b --factory-startup --python-exit-code 1 --python tests\blender_strand_look_test.py -- "$out\strand_look" }
Run-Suite "Bake keys (Blender)" { & $blender -b --factory-startup --python-exit-code 1 --python tests\blender_bake_keys_test.py -- "$out\bake_keys" }
Run-Suite "Bake Rig Animation (Blender)" { & $blender -b --factory-startup --python-exit-code 1 --python tests\blender_bake_test.py -- $arch "$out\bake" }
Run-Suite "Lip Sync maths" { & $py tests\lipsync_core_test.py }
Run-Suite "Lip Sync Import (Blender)" { & $blender -b --factory-startup --python-exit-code 1 --python tests\blender_lipsync_test.py -- $arch "$out\lipsync" }
Run-Suite "Blink and Eye Life maths" { & $py tests\eye_life_core_test.py }
Run-Suite "Blink and Eye Life (Blender)" { & $blender -b --factory-startup --python-exit-code 1 --python tests\blender_eye_life_test.py -- $arch "$out\eye_life" }
Run-Suite "Live Link Face maths" { & $py tests\livelink_core_test.py }
Run-Suite "Live Link Face (Blender)" { & $blender -b --factory-startup --python-exit-code 1 --python tests\blender_livelink_test.py -- $arch "$out\livelink" }
Run-Suite "Updates (Blender)" { & $blender -b --factory-startup --python-exit-code 1 --python tests\blender_updates_test.py }
Run-Suite "Bind maths" { & $py tests\bind_core_test.py }
Run-Suite "Bind to Body (Blender)" { & $blender -b --factory-startup --python tests\blender_bind_test.py -- $arch "$out\bind" }
Run-Suite "Bind to Garment (Blender)" { & $blender -b --factory-startup --python-exit-code 1 --python tests\blender_garment_test.py -- $arch "$out\garment" }
Run-Suite "Garment LODs maths" { & $py tests\garment_lod_core_test.py }
Run-Suite "Garment LODs (Blender)" { & $blender -b --factory-startup --python-exit-code 1 --python tests\blender_garment_lod_test.py -- $arch "$out\garment_lod" }
Run-Suite "Clothing Correctives maths" { & $py tests\correctives_core_test.py }
Run-Suite "Clothing Correctives (Blender)" { & $blender -b --factory-startup --python tests\blender_correctives_test.py -- $arch "$out\correctives" }
Run-Suite "Left-handed DNA (Blender)" { & $blender -b --factory-startup --python tests\blender_handedness_test.py -- $arch "$out\handedness" @leftFiles }
Run-Suite "Penetration maths" { & $py tests\penetration_core_test.py }
Run-Suite "Penetration Report (Blender)" { & $blender -b --factory-startup --python tests\blender_penetration_test.py -- $arch "$out\penetration" }
Run-Suite "Hand ROM maths" { & $py tests\hand_rom_core_test.py }
Run-Suite "Hand Range of Motion (Blender)" { & $blender -b --factory-startup --python-exit-code 1 --python tests\blender_hand_rom_test.py -- $arch "$out\hand_rom" }
Run-Suite "Push Out maths" { & $py tests\pushout_core_test.py }
Run-Suite "Push Out (Blender)" { & $blender -b --factory-startup --python-exit-code 1 --python tests\blender_pushout_test.py -- $arch "$out\pushout" }
Run-Suite "Hand Contact maths" { & $py tests\hand_contact_core_test.py "$arch\SKM_Body.dna" }
Run-Suite "Hand Contact Check (Blender)" { & $blender -b --factory-startup --python-exit-code 1 --python tests\blender_hand_contact_test.py -- $arch "$out\hand_contact" }
Run-Suite "Layer Check maths" { & $py tests\layers_core_test.py }
Run-Suite "Layer Check (Blender)" { & $blender -b --factory-startup --python-exit-code 1 --python tests\blender_layers_test.py -- $arch "$out\layers" }
Run-Suite "Hidden Skin maths" { & $py tests\hidden_skin_core_test.py }
Run-Suite "Hidden Skin (Blender)" { & $blender -b --factory-startup --python-exit-code 1 --python tests\blender_hidden_skin_test.py -- $arch "$out\hidden_skin" }
Run-Suite "Nails and Palms maths" { & $py tests\nails_core_test.py "$arch\SKM_Body.dna" }
Run-Suite "Nails and Palms (Blender)" { & $blender -b --factory-startup --python-exit-code 1 --python tests\blender_nails_test.py -- $arch "$out\nails" }
Run-Suite "Garment Refit maths" { & $py tests\refit_core_test.py }
Run-Suite "Hairstyle Library maths" { & $py tests\hair_style_core_test.py }
Run-Suite "Hairstyle Library (Blender)" { & $blender -b --factory-startup --python-exit-code 1 --python tests\blender_hair_style_test.py -- "$out\hair_style" $arch $tmpl }
Run-Suite "Refit to Character (Blender)" { & $blender -b --factory-startup --python-exit-code 1 --python tests\blender_refit_test.py -- $arch }
Run-Suite "Garment Atlas maths" { & $py tests\atlas_core_test.py }
Run-Suite "Garment Atlas (Blender)" { & $blender -b --factory-startup --python-exit-code 1 --python tests\blender_garment_atlas_test.py -- "$out\garment_atlas" }
Run-Suite "Nail Maker maths" { & $py tests\nail_maker_core_test.py "$arch\SKM_Body.dna" }
Run-Suite "Nail Maker (Blender)" { & $blender -b --factory-startup --python-exit-code 1 --python tests\blender_nail_maker_test.py -- $arch "$out\nail_maker" }
Run-Suite "Ring Fit maths" { & $py tests\ring_core_test.py "$arch\SKM_Body.dna" }
Run-Suite "Ring Fit (Blender)" { & $blender -b --factory-startup --python-exit-code 1 --python tests\blender_rings_test.py -- $arch "$out\rings" }
Run-Suite "Groom Refit maths" { & $py tests\groom_refit_core_test.py }
Run-Suite "Refit Groom (Blender)" { & $blender -b --factory-startup --python-exit-code 1 --python tests\blender_groom_refit_test.py -- $arch }
Run-Suite "Unreal export (Blender)" { & $blender -b --factory-startup --python tests\blender_export_test.py -- $arch "$out\ue_export" $tmpl }
Run-Suite "Extra Bones maths" { & $py tests\extra_bones_core_test.py }
Run-Suite "Extra Bones (Blender)" { & $blender -b --factory-startup --python tests\blender_extra_bones_test.py -- $arch "$out\extra_bones" }
Run-Suite "Send to Unreal (Blender)" { & $blender -b --factory-startup --python tests\blender_unreal_sync_test.py -- $arch "$out\unreal_sync" }
Run-Suite "Animation Round Trip maths" { & $py tests\anim_import_core_test.py "$out\anim_import" }
Run-Suite "Unreal face curves export script" { & $py tests\ue_export_face_curves_test.py "$out\ue_export_face_curves" }
Run-Suite "Animation Round Trip (Blender)" { & $blender -b --factory-startup --python tests\blender_anim_round_trip_test.py -- $arch "$out\anim_round_trip" }
Run-Suite "Batch Export (Blender)" { & $blender -b --factory-startup --python-exit-code 1 --python tests\blender_batch_export_test.py -- "$out\batch_export" $arch }
# opens Blender windows of its own (a display is needed, so not in CI)
Run-Suite "Batch Export (window)" { & $blender -b --factory-startup --python-exit-code 1 --python tests\blender_batch_export_window_test.py -- "$out\batch_window" }
Run-Suite "Unreal face curves script" { & $py tests\face_curves_script_test.py }
Run-Suite "Groom Binding Kit" { & $py tests\groom_binding_core_test.py }
Run-Suite "Groom Binding Kit (Blender)" { & $blender -b --factory-startup --python-exit-code 1 --python tests\blender_groom_binding_test.py -- $arch "$out\groom_binding" }
Run-Suite "Unreal Check rules" { & $py tests\unreal_check_core_test.py }
Run-Suite "ARKit Face Shapes maths" { & $py tests\arkit_core_test.py }
Run-Suite "ARKit Face Shapes (Blender)" { & $blender -b --factory-startup --python-exit-code 1 --python tests\blender_arkit_test.py -- $arch "$out\arkit" $tmpl }
Run-Suite "Send to Unreal link and Unreal script" { & $py tests\unreal_sync_core_test.py }
Run-Suite "Unreal Check (Blender)" { & $blender -b --factory-startup --python tests\blender_unreal_check_test.py -- $arch "$out\unreal_check" $tmpl }
Run-Suite "Contact Sheet layout" { & $py tests\contact_sheet_core_test.py }
Run-Suite "Contact Sheet (Blender)" { & $blender -b --factory-startup --python-exit-code 1 --python tests\blender_contact_sheet_test.py -- $tmpl "$out\contact_sheet" }
# opens a Blender window of its own (a display is needed, so not in CI)
Run-Suite "Contact Sheet (window)" { & $blender --factory-startup --enable-event-simulate --python tests\blender_contact_sheet_window_test.py -- $tmpl "$out\contact_sheet_window" }
Run-Suite "Unreal Look maths" { & $py tests\look_core_test.py }
Run-Suite "Unreal Look (Blender)" { & $blender -b --factory-startup --python-exit-code 1 --python tests\blender_look_test.py -- $arch "$out\look" }
Run-Suite "Attach Hair maths" { & $py tests\hair_attach_core_test.py }
Run-Suite "Attach Hair (Blender)" { & $blender -b --factory-startup --python-exit-code 1 --python tests\blender_attach_hair_test.py -- $arch "$out\attach_hair" $tmpl }
Run-Suite "Clean Up DNA rules" { & $py tests\dna_cleanup_core_test.py }
Run-Suite "Clean Up DNA (Blender)" { & $blender -b --factory-startup --python-exit-code 1 --python tests\blender_dna_cleanup_test.py -- "$out\dna_cleanup" $arch }
Run-Suite "Pose Stress Test maths" { & $py tests\stress_core_test.py $tmpl "$arch\SKM_Body.dna" }
Run-Suite "Pose Stress Test (Blender)" { & $blender -b --factory-startup --python tests\blender_stress_test.py -- $tmpl "$arch\SKM_Body.dna" "$out\stress" }
Run-Suite "Panels and menus (Blender)" { & $blender -b --factory-startup --python-exit-code 1 --python tests\blender_panels_test.py -- $arch $tmpl }
Run-Suite "Other buttons (Blender)" { & $blender -b --factory-startup --python-exit-code 1 --python tests\blender_operators_test.py -- $arch "$out\operators" }
Run-Suite "Tools together: rig (Blender)" { & $blender -b --factory-startup --python-exit-code 1 --python tests\blender_rig_fixes_test.py -- $arch "$out\rig_fixes" }
Run-Suite "Tools together: DNA (Blender)" { & $blender -b --factory-startup --python-exit-code 1 --python tests\blender_dna_fixes_test.py -- $tmpl $arch "$out\dna_fixes" }
Run-Suite "Tools together: export (Blender)" { & $blender -b --factory-startup --python-exit-code 1 --python tests\blender_export_fixes_test.py -- $arch "$out\export_fixes" }
Run-Suite "Tools together: textures (Blender)" { & $blender -b --factory-startup --python-exit-code 1 --python tests\blender_texture_order_test.py -- $arch "$out\texture_order" }
Run-Suite "Tools together: hair (Blender)" { & $blender -b --factory-startup --python-exit-code 1 --python tests\blender_hair_fixes_test.py -- $arch "$out\hair_fixes" }
Run-Suite "Assembler (Blender)" { & $blender -b --factory-startup --python-exit-code 1 --python tests\blender_assemble_test.py -- $arch "$out\assemble\one" }
Run-Suite "Assembler, split (Blender)" { & $blender -b --factory-startup --python-exit-code 1 --python tests\blender_assemble_test.py -- $arch "$out\assemble\split" split }
Run-Suite "Live face rig (Blender)" { & $blender -b --factory-startup --python-exit-code 1 --python tests\blender_rig_test.py -- "$arch\SKM_Face.dna" "$out\live_rig\rig" "CTRL_L_brow_down.ty=1" "CTRL_C_jaw.ty=1" }
Run-Suite "Materials (Blender)" { & $blender -b --factory-startup --python-exit-code 1 --python tests\blender_materials_test.py -- "$arch\SKM_Face.dna" $masks "$out\materials\skin" }

""
if ($failed) {
    "$($failed.Count) of $suites suites failed:"
    $failed | ForEach-Object { "  $_" }
    exit 1
}
"All $suites suites passed"
