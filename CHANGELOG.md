# Changelog

## [Unreleased]

## [0.7.0] - 2026-12-09

### Added
- A Support section in About: the app stays free, and a Buy me a coffee button opens GitHub Sponsors. After two weeks of days you actually used the app, a small Support heart appears in the footer for a week, at most every three months; "I already did" or "Don't remind me" stops it for good. Nothing is sent anywhere.

### Changed
- About shows the new round Long Weekend Labs logo, and its text and links are easier to read on the dark theme.

## [0.6.5] - 2026-11-07

The first public release since 0.5.0. It brings everything from 0.5.1 to 0.6.4: short videos and GIFs in the same queue as photos, choosing several faces in one photo, more natural swaps with crisper eyes, and no line above the eyebrows or around the mouth. Every change is listed by version in [CHANGELOG.md](https://github.com/longweekendlabs/swapio/blob/main/CHANGELOG.md).

### Fixed

- The app no longer crashes partway through a batch after you choose faces in the picker. The picker window was freed only after the batch had already resumed, and the batch's memory cleanup could run into it while it was half destroyed. The picker is now closed completely before processing continues.

## [0.6.4] - 2026-11-07

Swaps look natural again. Several steps added since 0.4.5 were each making the result look more pasted on; this release removes or narrows them.

### Fixed

- Eyes are crisper and keep their shape and gaze again, and skin tone is less flat. The detail face model returns to the earlier 1A version. The 1B version used since 0.5.0 drew paler, hazier, droopier eyes. Existing installs already have the 1A model; new installs download it during setup.
- No more line or lighter band above the eyebrows. Swapio used to paste the destination's own forehead back down to the brows, so its different skin tone ended in a visible edge. Only the original hairline is restored now.
- Smaller faces no longer come out airbrushed and orange. Careful compared the detail model with the older 128px model using the same recognition network that the older model is built on, so the older model always won the comparison and was then smoothed by restoration. Careful now keeps the detail model unless its likeness clearly fails.
- No more ring around open mouths. An open, clear mouth keeps the swapped lips and only the destination's teeth and tongue. The destination's whole mouth is still kept when something covers it, now with a softer edge.
- Photos you processed before are swapped again on the next run, instead of being skipped as already done.

## [0.6.3] - 2026-11-01

Local test package; a public release is pending approval.

### Fixed

- Image canvases and long source/destination captions no longer increase the window's size requirements when media loads. Captions shorten to fit and retain the full text in tooltips.
- Clip ranges are visibly greyed out while videos/GIFs are excluded or a photo is selected. Each clip keeps its own optional range; the defaults process the full clip.
- Excluded videos/GIFs no longer start duration checks or show processing notices. Enabling them combines the one-face-per-clip explanation with any long-clip warnings in one popup.
- About now links to longweekendlabs.app, GitHub and Feedback through the system browser, with the private application's library environment removed from the launched process.

### Added

- Select multiple numbered faces in the photo picker with ordinary clicks, including reflections. Preview/export/history use the chosen subset, and unselected faces stay untouched. Videos/GIFs continue to follow one selected face, with that limitation explained in their notice and picker.
- Source-portrait guidance explaining useful framing, lighting and expression without introducing an arbitrary minimum pixel size.

### Changed

- Package and desktop descriptions now cover photos, videos and GIFs. WebM input uses the same video workflow and exports MP4 with audio; it does not need a separate model or runtime.

## [0.6.2] - 2026-10-31

### Added

- GIF import through Add media and recursive folder import. Include videos / GIFs enables animations, locks Careful quality and supports per-GIF ranges and a two-second preview.
- GIF output preserves animation frame delays, loop count, dimensions and transparency, including composited input disposal and frame offsets. Zero or missing delays use 100 ms. Frames are processed and written incrementally; no extra runtime or download is needed.
- GIF-only queues show GIF output, while mixed video/GIF queues show that the output follows each input format. Verify the encoded frame count, timing and loop settings before reporting a save; clean partial GIFs after cancellation or failure.

## [0.6.1] - 2026-10-31

### Changed

- Photos and videos now share the main three-step workflow, one media queue and common preview/render buttons. Removed the separate Video tab.
- Include videos enables queued clips and locks quality to Careful while clips are present; unticking restores the previous photo quality. Video-only queues show MP4 output.
- Start/end controls sit below the queue and remember each clip's range. Import warns above one minute and again above three minutes. Video preview is now up to two seconds, with a confirmation explaining the processing time.
- Compact header with the app icon and description together; version and publisher credit move to the bottom right. Control rows keep their height as the window grows, and Details expands only when requested.
- The device indicator names CUDA or CPU, shows processing/idle state and reports CPU fallback. Processing models unload before switching between photo/video engines and before job completion.

Face-generation models and the accepted photo renderer are unchanged. Available for local source testing; downloadable packages have not been rebuilt.

## [0.6.0] - 2026-10-31

### Added

- Experimental Video tab using Careful face rendering, with per-clip person selection, start/end ranges, a three-second preview opened in your video player, and sequential queue rendering.
- Follow the selected person's original identity across frames. Leave uncertain matches unchanged and report their count instead of swapping another person.
- Keep rendering model and sampling decisions fixed within a scene, with limited alignment jitter damping. Existing eye, mouth and restoration settings apply to video too.
- Export verified MP4 video with audio, displayed orientation and average frame rate. Require the computer's FFmpeg and ffprobe, stream frames without an image-file sequence, clean partial movies after cancellation or failure, and release processing models after each job.

## [0.5.11] - 2026-10-31

### Fixed

- Preserve a continuous destination forehead with a smooth transition around the temples, preserving generated brows. Restoring isolated skin patches over invented hair could leave curved dark borders and mismatched patches.
- Reprocess previous outputs after the forehead-compositing correction.

## [0.5.9] - 2026-10-31

### Fixed

- Unload processing models after each preview or batch, including cancellation and errors, to release idle GPU memory for other apps. Preview images remain available.
- Show an idle status after cleanup. Models reload automatically for the next job, which adds a short startup delay; photos within a batch still share loaded models.

## [0.5.8] - 2026-10-31

### Fixed

- Preserve the destination hairline and restore bare forehead/temple skin where the swap or restoration model invents extra hair. Generated facial features remain protected from this correction.
- Reprocess previous outputs after the hairline-compositing update.

## [0.5.7] - 2026-10-31

### Added

- An explicit installed-package diagnostic runs a real selected-face swap and writes a verification report without changing saved preferences.

### Fixed

- Recover identity-model CUDA failures by retrying the same selected face on CPU and retaining that recovery for the session, instead of failing subsequent photos too.
- Reduce CUDA workspace reservations for face analysis, identity swapping and restoration so warmed-up models leave more GPU memory available.
- Show failed batches as warnings with the first error and expandable failure details. Failed photos are explicitly reported as having no new output.
- Notify KDE file-manager views after saved photos and again at batch completion, so missed filesystem updates do not leave Dolphin showing an empty output folder.
- Log full output paths and reject missing or empty output files before reporting them saved.
- Recover generated eye texture at smaller sizes too, and reuse restoration detail in Careful and Best instead of leaving blurred lids in partially restored faces.
- Target-eye preservation now includes eyelids and lashes instead of keeping sharp eyeballs inside blurred generated lids.
- Restore CUDA quality swapping with conservative GPU kernel settings and a checked CPU retry for invalid output or GPU failures.
- Pin the face-analysis library to the compatible release so CUDA installations do not also pull in a conflicting CPU runtime.
- Prepare inference-library imports before Qt to avoid slow first-preview imports in the worker thread.
- For smaller faces, Careful and Best compare both local face models against the source portrait, selecting a stronger replacement when the finished result gives a clear likeness gain. Larger faces and similar matches keep the existing detailed result.
- Careful restores detail in stronger replacements with a bounded strength and checks that restoration retains the likeness gain. The restoration slider still disables or limits this pass.
- Reprocess unchanged batches after this face-processing change instead of skipping previous outputs.

## [0.5.0] - 2026-10-14

### Added

- Optional face selection for photos with several people. Choose a numbered face before preview or batch processing, skip a photo, stop the batch, or reset remembered choices.
- Batch history distinguishes different selected faces in the same photo.

### Changed

- Careful is the default processing mode, with adaptive eye-detail recovery for large faces and tilted heads.
- Eye-detail restoration checks each eye's geometry and detail before applying it. Restoration strength controls the maximum change.
- Target-eye preservation is optional and off by default, with a label explaining that it also keeps the target's eye colour.
- Use the updated quality face model and verify the mouth-protection models during setup.

### Fixed

- Reduce checkerboard texture and misalignment around eyes when combining quality-model samples.
- Improve blending around open mouths, tongues, lips and foreground objects, including dark seams at mouth corners.
- Preserve the face blend through head rotation and avoid affecting another person's face.
- Prevent Fedora RPM conflicts with Speech Bubble Editor and other applications that bundle the same Qt libraries.

### Removed

- Retire source skin-tone matching and its saved settings. It does not change the target's body tone reliably.

## 0.4.6 - 2026-09-03

- Relicense Swapio's own source code under MIT.
- Document the Qt/LGPL, ONNX Runtime, OpenCV, NumPy and Pillow terms that apply to the libraries inside the packages.
- Declare the package license as MIT AND LGPL-3.0-only instead of proprietary.

## 0.4.5 - 2026-09-03

- Keep the destination photo's own eyeballs, moved onto the swapped eyelids so they line up.
- Fix the hard white catchlight and flat iris the 256px swapper draws in place of a real eye.
- Add a restoration strength control and lower the default, so Best sharpens without repainting the face.
- Default new installations to JPEG output instead of PNG.

## 0.4.4 - 2026-09-03

- Fix every model download failing certificate verification on Fedora and other non-Debian systems.
- Verify downloads against the certificate bundle inside the package instead of the build machine's OpenSSL paths.

## 0.4.3 - 2026-09-02

- Add a **Best** processing quality that restores the swapped face with GPEN-BFR 1024.
- Recover eyelash, eyelid, iris and tooth detail that the 256px swapper cannot resolve.
- Fix soft swaps caused by bilinear resampling: align and paste faces with Lanczos instead.
- Download and verify the face restoration model alongside the existing four.
- Bump the batch-processing revision so existing photos are regenerated with the sharper resampling.

## 0.4.2 - 2026-08-06

- Detect close-up faces and raise Careful processing from 512px to 768px or 1024px automatically.
- Preserve more of the target teeth edges and use scale-aware mouth feathering on large faces.
- Enable inner-mouth and teeth preservation by default for new installations.
- Remove hair color, face/body skin-tone matching, appearance-model downloads, and their runtime.
- Keep Model Management focused on the detector, identity encoder, and two face swappers.
- Bump the batch-processing revision so existing photos are regenerated with the close-up fix.

## 0.4.1 - 2026-08-06

- Add Settings and Model Management pages under the hamburger menu.
- Add a resumable, checksum-verified optional FASHN Human Parser download.
- Extend source skin-tone matching to visible torso, arms, hands, legs, and feet.
- Keep target lighting and texture while transferring source tone in preview and batch.
- Pause hair recoloring after the evaluated large model failed real-photo quality checks.
- Keep optional appearance models out of the application package and Git history.

## 0.4.0 - 2026-08-06

- Add offline photo appearance controls to preview and batch processing.
- Add natural hair-color presets, a native custom color picker, and source-hair matching.
- Add a hair-color strength control that retains local texture, highlights, and shadows.
- Add conservative source skin-tone matching for the selected face, ears, and neck.
- Use a verified MIT-licensed BiSeNet ONNX parser to isolate appearance regions.
- Reject disconnected hair belonging to a nearby person instead of recoloring it.
- Include every appearance setting in repeat-batch history so changed settings rerun.
- Keep the source, destination, and preview canvases aligned above equal-height footers.
- Make inner-mouth preservation opt-in by default after real-photo quality evaluation.

## 0.3.1 - 2026-08-06

- Add an enabled-by-default option to preserve the target's inner mouth and teeth.
- Use the Buffalo 106-point landmark model to isolate the inner-lip contour precisely.
- Keep lips and surrounding facial identity swapped while restoring only teeth, tongue,
  and oral-cavity pixels with a softly feathered mask.
- Avoid applying the preservation mask when the lips are closed.
- Include the mouth-preservation setting in repeat-batch history so changed settings rerun.
- Keep the source and preview canvases inside their cards at compact window heights.

## 0.3.0 - 2026-08-06

- Recalculate the safe sibling output folder whenever a destination folder is selected.
- Keep a persistent `.swapio-history.json` manifest inside each output folder.
- Skip unchanged photos already completed with the same source and processing settings.
- Reprocess photos when an input changes, settings change, the output is removed, or the
  repeat-batch protection is deliberately disabled.
- Report newly saved, unchanged, and failed photos as separate batch counts.

## 0.2.0 - 2026-08-05

- Prevent black HyperSwap previews caused by non-finite CUDA model output.
- Keep CUDA face detection while using the stable CPU path for quality swaps.
- Reject corrupted model pixels before they can be pasted or saved.
- Automatically propose a safe sibling output folder and enable batch swapping without an extra browse step.
- Make 512px HyperSwap processing the default quality mode.
- Add balanced 256px HyperSwap and fast 128px InSwapper modes.
- Save lossless PNG by default so pixels outside the face composite remain exact.
- Add an optional JPEG 98 output mode for smaller files.
- Use native KDE/Zenity file dialogs and remember each picker location.
- Show the version and Long Weekend Labs credit in the main window.
- Add a hamburger menu with About, GitHub, and Quit actions.
- Add a first-run model setup dialog with license acknowledgement, live download progress,
  verification status, cancellation, retry, and offline-ready confirmation.
- Fix native KDE file and folder pickers in packaged builds by isolating system Qt libraries
  from Swapio's bundled Qt runtime, with a fallback if a native picker crashes.
- Restore CUDA support in a model-less public RPM profile and report the provider used by
  loaded model sessions.
- Keep the CUDA RPM portable and below the release-size target by using system CUDA 12/cuDNN 9
  libraries rather than copying the build machine's complete toolkit.
- Open completed output folders through the native file manager with an isolated environment.
- Keep destination action buttons uniform and readable at the minimum window size.
- Name outputs as `original_swapped_DDMMYYYY-HHMMSS.ext`, with collision protection.
- Allow each source portrait to have a remembered character name, producing
  `CharacterName_swapped_DDMMYYYY-HHMMSS.ext` instead of camera-origin filenames.

## 0.1.0 - 2026-08-05

- Initial offline still-image preview and batch swapping workflow.
