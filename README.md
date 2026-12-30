<div align="center">
<img alt="" src="https://raw.githubusercontent.com/Ceynou/neocr/refs/heads/master/neocr/data/icon.png" height="128" style="border-radius: 100%;">
<h1>neocr</h1>
</div>

neocr is a text recognition tool that continuously scans for images and performs OCR (Optical Character Recognition) on them. Its main focus is Japanese, but it works for many other languages.

## Demo

### Visual novel

https://github.com/user-attachments/assets/f2196b23-f2e7-4521-820a-88c8bedb9d8e

### Manga

https://github.com/user-attachments/assets/f061854d-d20f-43e8-8c96-af5a0ea26f43

## Installation/basic usage (easy Windows/macOS packages)

Easy to install Windows and macOS packages can be downloaded [here](https://github.com/Ceynou/neocr/releases).
- On Windows, just extract the zip anywhere and double click on "neocr".
- On macOS, just double click on the dmg and drag the neocr app to the Application folder, like most macOS apps. You will be asked to grant two permissions to neocr the first time it starts (Accessibility and Screen Capture), just follow the prompts to do so.
- A "Log Viewer" window will shop up, showing information messages. A tray icon in the macOS menu bar/Windows task bar will show up. You can close the log viewer if you want.
- By default neocr monitors the clipboard for images and outputs recognized text back to the clipboard. You can change this from the configuration, accessible from the tray icon.
- With a left click on the tray icon you can pause/unpause on Windows, from the right click menu (left click on macOS) you can change the engine, pause/unpause, change the screen capture area selection, take a screenshot of the selected screen/window, launch the configuration, and reopen the log viewer if you closed it. The icon will be dimmed to show when neocr is paused.
- Packaged runtimes depend on the build's selected extras; model weights are not bundled. Missing assets or dependencies are reported when selecting a pipeline. The tray icon is always enabled in these packages.

## Installation (terminal+Python, all operating systems)

neocr has been tested on Python 3.11 to 3.14. It can be installed with `pip install neocr` after you install Python. You also need to have one or more OCR engines, check the list below for instructions. I recommend installing at least Google Lens on any operating system, and OneOCR if you are on Windows. Bing is pre-installed, Apple Vision and Live Text come pre-installed on macOS.

## Usage (terminal)

```shell
neocr
```

This default behavior monitors the clipboard for images and writes the active pipeline's output back to the clipboard. New configurations default to JSON; select Text in the pipeline's Output group for plain transcription. The default local pipeline (`manga_blocks`: AnimeText, PP-OCRv6 lines, charspot v2) requires its extras, `pip install "neocr[detect-onnx,ppocr-v6,manga-ocr-charspot]"`, and cached weights, or select another configured pipeline explicitly.

```shell
neocr_config
```

This opens the interface where you can change all the options.

From the terminal window you can pause/unpause with `p` or terminate with `t`/`q`, switch between engines with `s` or the engine-specific keys (from the engine list below).\
The tray icon can also be used as explained above.\
All command-line options and their descriptions can be viewed with: `neocr -h`.

## Main features

- Multiple input sources: clipboard, folders, websockets, unix domain socket, screen capture, OBS
- Multiple output destinations: clipboard, text files, and websockets
- Integrates well with Windows, macOS and Linux, supporting operating system features like notifications and a tray icon
- Capture from specific screen areas, windows, of areas within windows (window capture is only supported on Windows/macOS/Wayland). This also tries to capture entire sentences and filter all repetitions. If you use an online engine like Lens I recommend setting a secondary local engine (OneOCR on Windows, Apple Live Text on macOS and meikiocr on Linux). With this "two pass" system only the changed areas are sent to the online service, allowing for both speed and accuracy
- Control from the tray icon or the terminal window
- Control from anywhere through keyboard shortcuts: you can set hotkeys for pausing, switching engines, taking a screenshot of the selected screen/window and changing the screen capture area selection
- Read from a unix domain socket `/tmp/neocr.sock` on macOS/Linux
- Furigana filter, works by default with Japanese text (both vertical and horizontal)

## Manual configuration

The configuration file is stored in `~/.config/neocr_config.ini` on Linux/macOS, or `C:\Users\yourusername\.config\neocr_config.ini` on Windows.\
A sample config file is available at: [neocr_config.ini](https://raw.githubusercontent.com/Ceynou/neocr/master/neocr_config.ini)

## Notes about Linux support

While I've done all I could to support Linux (specifically Wayland), not everything might work with all setups. Specifically:

- There are two ways of reading images from and writing text to the clipboard on Wayland. One requires a compositor which supports the extension "ext-data-control" and this should work out of the box with neocr by default. [ext_data_control compatibility chart](https://wayland.app/protocols/wayland-protocols/336#compositor-support) (worth noting GNOME/Mutter doesn't support it, but e.g. KDE/KWin does).\
The alternative is through `wl-clipboard` (preinstalled in most distributions), but this will try to steal your focus constantly (due to Wayland's security design), limiting usability.\
To switch to wl-clipboard, enable `wayland_use_wlclipboard` in `neocr_config` -> Advanced.
- Reading from screen capture works on Wayland. The way it's designed is that your monitor/monitor selection/window selection in the operating system popup counts as a "virtual screen" to neocr.\
By default the automatic coordinate selector will be launched to select one/more areas, as explained above.\
Using "whole screen" 1 in the configuration/`neocr -r=screencapture -sa=screen_1` will use the whole selection.\
Using manual window names is not supported and will be ignored.
- Keyboard combos/keyboard inputs in the coordinate selector might not work on Wayland. From my own testing they work on KDE (if you enable keyboard access in "Legacy X11 App Support" under "Application Permissions") but not GNOME. A workaround involves running pynput with the uinput backend, but this requires exposing your input devices (they will be accessible without root):\
`sudo chmod u+s $(which dumpkeys)`\
`sudo usermod -a -G $(stat -c %G /dev/input/event0) $(whoami)`\
Then launch neocr with: `PYNPUT_BACKEND_KEYBOARD=uinput neocr -r screencapture` or add `PYNPUT_BACKEND_KEYBOARD=uinput` to your environment variables.
- The tray icon requires installing [this extension](https://extensions.gnome.org/extension/615/appindicator-support) on GNOME (works out of the box on KDE)
- X11 partially works but uses more resources for scanning the clipboard and doesn't support window capturing at all (only screens/screen selections).

## Supported engines

Text detectors and recognizers can be paired, while unified engines use a full-image pass. Run `neocr --list-engines` for native capabilities, parameter defaults and documentation evidence. Model files are loaded from the cache by default; missing files are reported rather than downloaded unless you explicitly enable model downloads. See the [audited model catalog](docs/models.md) for model limitations, recommendations and tested runtimes.

### Local
- Chrome Screen AI (`screenai`) - Google's local OCR from Chrome: fast on the CPU, many scripts, with a box for each character. On manga it is far less accurate than the `ppocr_v6` pair (see [docs/evaluation.md](docs/evaluation.md)). With `allow_model_downloads = true` the first use downloads about 100 MB for Windows, macOS or Linux (x86-64); you can also extract the zip for your system from [this link](https://chrome-infra-packages.appspot.com/p/chromium/third_party/screen-ai) to `C:/Users/yourusername/.config/screen_ai` (Windows) or `~/.config/screen_ai` (macOS/Linux). → Terminal: install with `pip install "neocr[screenai]"`, key: `j`
- OneOCR - **Windows 10/11 only - Recommended** - One of the best local engines to date. On Windows 11, setup will be done automatically if you have Snipping Tool from the Microsoft Store (it's installed by default). On Windows 10 you need to copy 3 system files from Windows 11 to use it, refer to the readme [here](https://github.com/AuroraWright/oneocr). It can also be used by installing oneocr on a Windows virtual machine and running the server there (`oneocr_serve`) and specifying the IP address of the Windows VM/machine in the config file. → Terminal: install with `pip install "neocr[oneocr]"`, key: `z`
- Apple Live Text (VisionKit framework) - **macOS only - Recommended** - One of the best local engines to date. It should be the same as Vision except that in Sonoma Apple added vertical text reading. → Terminal key: `d`
- Apple Vision framework - **macOS only** - Older version of Live Text. → Terminal key: `a`

### Local detectors (pair with any recognizer)
- [meiki.text.detect](https://huggingface.co/rtr46/meiki.text.detect.v0) (`meiki`) - Low-latency text detection tuned for Japanese video games. → install with `pip install "neocr[meiki]"`
- [AnimeText_yolo](https://huggingface.co/deepghs/AnimeText_yolo) (`animetext`) - YOLO12 text-block detectors, five sizes (n/s/m/l/x). `m` at 640 px is the default: as `region_detector` it halved the block errors of the PP-OCRv6 pair on the local ground truth. → install with `pip install "neocr[detect-onnx]"`, or `pip install "neocr[detect-ultralytics]"` for `variant = pt`
- `ppocr_v6_det`: Kellenok's manga-tuned PP-OCRv6 tiny line detector (v0.3 by default; `version` selects v0.2 or v0.1). With `ppocr_v6_rec`, and `animetext` as `region_detector`, it reads the 12 annotated pages at a native-line CER of 0.085 (see [docs/evaluation.md](docs/evaluation.md)). Install with `pip install "neocr[ppocr-v6]"`.
- [Hayai YOLO26 segmentation](https://huggingface.co/JustANormalTinkerer/hayai-yolo26m-segmentation-better) (`hayai_seg`) - Manga page layout with instance masks (text/onomatopoeia/bubble/panel). `variant = 26l` finds panels better, `26m` (default) text and bubbles. → install with `pip install "neocr[detect-onnx]"`

- [Manga RT-DETRv4](https://huggingface.co/tori29umai/rtdetrv4-x-manga109s_v4) (`manga_rtdetr`) - Text, sound effects, bubbles and panels as boxes. The best local detector of sound effects, and the alternative to `animetext` when text must be told from sound effects; about 3 s per page on a CPU. The repository states no licence. → install with `pip install "neocr[detect-onnx]"`

### Local recognizers (pair with any detector)
- [Hayai OCR v2.7](https://huggingface.co/JustANormalTinkerer/hayai-ocr-v2.7-supernova) (`hayai`) - Multilingual (ja/zh/ko/en) crop reader that handles vertical text without rotation. → install with `pip install "neocr[hayai]"`
- meiki.text.recognition (`meiki`) - Character-level recognition with bounding boxes; vertical model included. → install with `pip install "neocr[meiki]"`
- `ppocr_v6_rec`: Kellenok's Japanese/Chinese line recognizer (v0.3 by default), with CTC confidence; reads under 0.5 are hidden by default, as in PaddleOCR. The most accurate line reader on the local ground truth and the fastest. Install with `pip install "neocr[ppocr-v6]"`.
- [PaddleOCR-VL 1.8 manga](https://huggingface.co/sorryhyun/paddleocr-vl-1.8-manga-ft) (`paddleocr_vl_manga`) - sorryhyun's manga/SFX reader for Japanese, Korean and Chinese. Much heavier than the other crop readers. → install with `pip install "neocr[paddleocr-vl-manga]"`
- [manga-ocr-charspot v2](https://huggingface.co/muscgab/manga-ocr-charspot-v2-base) (`manga_ocr_charspot`) - Japanese text-box reader by character detection: per-character boxes and scores, learned reading order, ruby removed by the model, no decoder. `variant = base` (default), `small`, `tiny` or `nano`. The most accurate reader of Japanese balloons here, best with `animetext` and `ppocr_v6_det` (pipeline `manga_blocks`). It also works without a line detector: pair it with `animetext` and its characters give the lines. Its character boxes also make it the `aligner` for block recognition. → install with `pip install "neocr[manga-ocr-charspot]"`
- [manga-ocr-ar](https://huggingface.co/muscgab/manga-ocr-ar-experimental) (`manga_ocr_ar`) - experimental autoregressive Japanese text-box reader, branch `ns3-98k`. → install with `pip install "neocr[manga-ocr-ar]"`
- AR emits the AnimeText-OCR placeholder sentence for crops without text; it is returned as no text by default (`drop_placeholder`). The weights of `manga_ocr_ar` and `manga_text_mask` are for non-commercial use; see their cards.

### Text masks (optional third stage)
- [manga-text-mask-birefnet](https://huggingface.co/muscgab/manga-text-mask-birefnet) (`manga_text_mask`) - Text pixels of each crop, set as `masker` of a pipeline. The mask is exported with the layout; `mask_crops = true` also hides the artwork from the recognizer, which did not improve accuracy on the local ground truth. → install with `pip install "neocr[manga-text-mask]"`

### Vulkan (any GPU, including AMD without ROCm)

`backend = ncnn` in the parameters of `animetext`, `hayai`, `hayai_seg`,
`manga_ocr_ar`, `ppocr_v6_det` or `ppocr_v6_rec` runs the
model on the GPU: `pip install "neocr[ncnn]"` besides the model's own extra. The first use
converts the model once; `neocr --convert-ncnn ENGINE` does it ahead of time and
`neocr --convert-ncnn` lists the engines. The text decoders of the readers
stay on the CPU. `precision = fp16` (`variant` for PP-OCRv6) is faster still on
many GPUs. On Linux a conversion that would leave less than 3 GB of memory free is stopped
with an error. Timings are in [docs/evaluation.md](docs/evaluation.md).

### Local unified (other)
- WinRT OCR: **Windows 10/11 only** - It can also be used by installing winocr on a Windows virtual machine and running the server there (`winocr_serve`) and specifying the IP address of the Windows VM/machine in the config file. → Terminal: install with `pip install "neocr[winocr]"`, key: `w`

### Cloud
- Google Lens - **Recommended** - Arguably the best OCR engine to date. → Terminal: install with `pip install "neocr[lens]"`, key: `l`
- Bing - **Recommended** - Close second best. → Terminal key: `b`
- Google Vision - You need a service account .json file named google_vision.json in `user directory/.config/` → Terminal: install with `pip install "neocr[gvision]"`, key: `g`
- Azure Document Intelligence - You need to specify an api key and an endpoint in the config file → Terminal: install with `pip install "neocr[azure]"`, key: `v`
- OCRSpace - You need to specify an api key in the config file. → Terminal key: `o`

## Pipeline Configuration

`manga_ocr_charspot` finds the characters of a whole text box and their order, so with a
region detector (`detector = animetext`) the lines of each balloon come from its characters.

Two of the shipped pipelines are meant for manga pages:

| Pipeline | Stages | Use it for |
|---|---|---|
| `manga_blocks` (default) | AnimeText, PP-OCRv6 lines, charspot v2 base | Accuracy on Japanese: half the misread letters on held-out Manga109-s volumes, about twice the time |
| `manga_lines` | AnimeText, PP-OCRv6 lines, PP-OCRv6 reader | Speed, Chinese, and dots and long dashes written as printed |

Select the other with `engines = manga_lines`. Both need `pip install "neocr[detect-onnx,ppocr-v6]"`, and
`manga_blocks` also `manga-ocr-charspot`. The measurements are in [docs/evaluation.md](docs/evaluation.md).

Any detector pairs with any recognizer; a pipeline is either a pair, a
unified engine, or a cascade (`region_detector` + `detector` +
`recognizer`, e.g. AnimeText YOLO regions → PP-OCRv6 lines →
Hayai recognition). Define named pipelines in the config:

```ini
[pipeline.manga]
region_detector = animetext
detector = ppocr_v6_det
recognizer = ppocr_v6_rec
preload = true

[pipeline.manga_x]
region_detector = animetext
detector = ppocr_v6_det
recognizer = hayai
normalization_nfkc = true
```

Text regions nested in another region of the same class (a balloon returned
together with its own columns) are merged into their container by default
(`region_contain_action = merge`, `region_contain_thresh = 0.8`); `drop` keeps
only the higher-scored box and `keep` returns the detector output. IoU
suppression misses these boxes, and score order cannot decide them because the
inner fragment often scores higher. AnimeText's ONNX variant returns raw
candidates; `region_nms = true` re-enables IoU suppression for it. The comictxt
spellings are accepted too: `--set region.nms=true`,
`--set region.contain_action=keep`.

Line detectors without their own blocks group lines into balloons
(`group_lines`, a port of Chimahon's line merger). With a region detector,
`split_regions` separates balloons that it returned as one region. Ruby is filtered with
Chimahon's hybrid furigana rules, unless the reader leaves it out by itself (charspot). `recognition_unit = block` reads each block
once instead of each line, which suits text-box readers, then places the text
back on the lines: by the recognizer's character boxes, by an `aligner` stage
(a character-box reader such as `manga_ocr_charspot`), or by line length:

```ini
[pipeline.manga_ar]
region_detector = animetext
detector = ppocr_v6_det
recognizer = manga_ocr_ar
aligner = manga_ocr_charspot
recognition_unit = block
```

Processing is configured only on pipelines. There is no global Processing
tab. The pipeline editor groups Models, Image Preparation, Detection &
Layout, Text Cleanup, and Output, with tooltips and a Recommended/Customized
indicator on each processing control. Explicit overrides, including `false`,
are preserved. Shared model sources and credentials are not reset when you
restore processing recommendations.

Pipelines not preloaded remain available on demand. Processing resolves as
**model/pipeline recommendations < explicit pipeline overrides < request
overrides**. Use dotted keys such as `detector.thresh = 0.15` or
`recognizer.batch_size = 4` for model tuning scoped to one pipeline.

On explicit editor Save, old global processing keys are removed and the
original configuration is backed up to `.before-pipeline-processing.bak`.
The removed engines are not silently substituted; affected named pipelines
must select a replacement. Cached weights are never deleted by migration.

Block readings keep `block_text` and the alignment method in each paragraph's
`detection_metadata`; its lines are still the detected lines.

JSON keeps the existing `paragraphs` tree and adds `layout_regions`, including
class labels/IDs, source, confidence, polygons, parent links, and losslessly
compressed masks. Region-only models do not claim native line boxes. Read
[the pipeline guide](docs/specs/pipeline-management.md) for details.

## Testing And Inspection

Run fast regressions with `python -m unittest discover -s tests -v`. GUI tests
require a Tk display; cached-model tests are skipped by default.
Cached-model tests are opt-in with `NEOCR_MODEL_TESTS=1` and should be run
with `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`.

`neocr_benchmark --pipeline NAME --paths FOLDER --output REPORT_FOLDER`
writes metrics, reader-facing JSON and original-coordinate overlay PNGs.
Only adjacent `.json` annotations are treated as ground truth; `.mokuro`
files are not. Use `--hygiene-only` for visual test sets. Extra predicted text
counts as insertions, matching uses geometry rather than convenient text
similarity, and region-level, native-line and page-order CER are reported
separately. Scores are not directly comparable to the optimistic 2.x metric.
See [the evaluation notes](docs/evaluation.md) for the small local sample and
its limitations; smoke execution does not establish general OCR accuracy.

## Adding new engines

Engines are plain Python modules dropped into `neocr/engines/detectors/`, `neocr/engines/recognizers/` or `neocr/engines/unified/`; they are discovered automatically by duck-typing (no registration lists, no forced inheritance):

- a **detector** implements `detect_bboxes(image) -> OcrDetectionResult`, and can optionally expose `detect_masks()`, `detect_classes()` or `detect_confidence()`;
- a **recognizer** implements `recognize_texts(image, crops, detections) -> OcrTextResult`;
- a **unified** engine implements `read_full_image(image) -> OcrResult`.

Return as much native metadata as the model produces. Declare a `PARAMS`
schema, a `RECOMMENDED_PROCESSING` mapping, a precise capability description,
and documentation evidence. Model-specific tensor preprocessing remains in
the adapter. Use the shared model resolver for explicit file/variant
selection; it never silently substitutes an incompatible checkpoint.

## Links

<a href="https://pypi.org/project/neocr">
	<img alt="Available on PyPI" title="Available on PyPI" src="https://img.shields.io/pypi/v/neocr?label=pypi&color=ffd242">
</a>

## Acknowledgments

This uses code from/references these people/projects:
- Viola for working on the Google Lens implementation (twice!) and helping with the pyobjc VisionKit code!
- @rtr46 for contributing a big overhaul allowing for coordinate support and JSON output, and for the initial Chrome Screen AI implementation!
- @bpwhelan for contributing code for other language support and for his ideas (like two pass processing) originally implemented in the Game Sentence Miner fork of neocr
- @bropines for the Bing code
- @ronaldoussoren for helping with the pyobjc VisionKit code
- [Manga OCR](https://github.com/kha-white/manga-ocr) for inspiring and being the project neocr was originally derived from
- [Mokuro](https://github.com/kha-white/mokuro) for the comic text detector integration code
- [ocrmac](https://github.com/straussmaximilian/ocrmac) for the Apple Vision framework API
- [ccylin2000_lipboard_monitor](https://github.com/vaimalaviya1233/ccylin2000_lipboard_monitor) for the Windows clipboard polling code
- vicky for the demo videos in this readme!
- nao for the awesome icon!
- [Steffo](https://github.com/Steffo99) for all his help in automating packaging/distribution with Github Actions!
- [kamperemu](https://github.com/kamperemu) for the OBS source implementation!
- [KamWithK](https://github.com/KamWithK) and [Manhhao](https://github.com/Manhhao) for improving the Wayland mss shim to not require python-dbus and for session persistence
