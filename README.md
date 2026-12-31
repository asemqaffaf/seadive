<img src="site/icon.png" width="96" alt="">

# Seadive

A free, open-source AI agent for macOS. [Page and download](https://asemqaffaf.github.io/seadive/)

Seadive does tasks on your Mac. You type or say what you want in a small bar, and Seadive works in your apps with the mouse, the keyboard and macOS itself. The model runs on your own Mac with [LM Studio](https://lmstudio.ai), or at Anthropic, OpenAI or Google if you choose Claude, ChatGPT or Gemini.

## Install

You need a Mac with Apple silicon, macOS 14.5 or later, 16 GB of memory and about 4 GB of free space for the model.

1. Open Terminal, paste this line and press Return:

   ```sh
   curl -fsSL https://asemqaffaf.github.io/seadive/install.sh | sh
   ```

   It downloads the newest release from GitHub, compares its checksum and puts Seadive in Applications. It needs no password and changes no setting of macOS. Seadive is not checked by Apple yet, so [read the script](site/install.sh) first if you like. The same line installs an update.
2. Open Seadive. It shows what is still missing: two permissions of macOS, LM Studio and a model.

You can also download the zip from the [newest release](https://github.com/asemqaffaf/seadive/releases/latest) and move Seadive to Applications. After a download in the browser, macOS refuses to open it the first time: open *System Settings → Privacy & Security* and click *Open Anyway*.

Press ⌘⇧Space to open the bar. Press Esc twice, or move the mouse, to stop Seadive.

| Mode | What Seadive does alone |
| :--- | :--- |
| Preview | Nothing. It shows what it would do. |
| Ask first | Asks before every click and keystroke. |
| Auto | Asks before it changes something. |
| Super | Everything, without asking. |

### Claude, ChatGPT or Gemini instead of a local model

Choose it in the settings under *More → Runs on* and paste a key. *Get a key* opens the right page. The services charge for each request, and a Claude or ChatGPT plan does not include this. A local model is free and needs no key.

With Gemini, *Automatic* is the fastest choice: Seadive asks Google's two quickest models at the same time and takes the first answer. Each question therefore counts toward the limits of both. If you choose another model and it is busy or slow, a quick one answers instead.

## Privacy

- With LM Studio, your requests and screenshots stay on your Mac. With Claude, ChatGPT or Gemini, they go to Anthropic, OpenAI or Google.
- Seadive keeps screenshots of every task in `~/.seadive/sessions` for a week. You can change that in the settings.
- Your keys for Claude, ChatGPT and Gemini are kept in the keychain. The log and crash reports are in `~/Library/Logs/Seadive` and are never sent.
- Once per start Seadive asks GitHub for the newest version. You can turn that off in the settings.

## Develop

```bash
uv sync --extra desktop --extra claude --extra mcp --extra dev   # everything for the app and the tests
uv run seadive app                        # start Seadive from this folder
uv run seadive install-app                # ~/Applications/Seadive.app that starts this folder
uv run pytest -q
```

### Release

1. Set the version in `src/hai/__init__.py` and `pyproject.toml`, run `uv lock`, and add it to `CHANGELOG.md`.
2. `uv run seadive check --live` does fixed requests with the real model and real tasks on your Mac. All have to pass. `--provider claude`, `--provider chatgpt` or `--provider gemini` checks those instead, which costs money.
3. `packaging/build.sh` builds `dist/Seadive.app` and tests that nothing is missing in it.
4. Push the tag `v<version>`, and add `dist/Seadive-<version>.zip` to its release on GitHub. Seadive looks there for new versions. The page in `site` goes online with every push to main, and has the version and the link to the zip in it.

The command line, the design and the research behind Seadive are in [docs](docs/05-command-line-and-background.md). The page is in `site`.

## Contribute

Problems and ideas go to [Issues](https://github.com/asemqaffaf/seadive/issues), and changes are welcome as pull requests. Seadive has to work in every app, so please add nothing that is made for a single one, and add a test for what you fix.

## License

Copyright (c) 2026 Asem Qaffaf. The code is free under the [GNU General Public License, version 3](LICENSE): whoever distributes a changed version has to share its code too. It comes without any warranty.

The name Seadive and its icon are not part of that. Please give your own version another name and icon.
