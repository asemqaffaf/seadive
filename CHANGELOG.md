# Changelog

## 0.3.10

- Much faster on Mac: screenshots and text reading now use macOS directly in memory instead of launching `screencapture` or writing temp files, and startup no longer takes a second screenshot.
- Opening apps, creating new documents, and loading websites move on as soon as they are ready instead of waiting fixed delays; mouse glides, typing, image diffing, and app listing are all much quicker.
- Audit screenshot annotation and status-only pointer updates no longer block actions, and the collapsed bar no longer pushes megabytes of hidden screenshots to the UI.
- Direct web search-and-answer requests and plain on-screen questions skip the planning request altogether.
- Claude and ChatGPT now plan ahead, join follow-ups with planning, compare two screenshots in one request, and reuse pooled connections; Gemini keeps four connections warm and pre-warms at startup, and local models reuse connections too.

## 0.3.9

- Gemini is faster again. Seadive asks Google's two quickest models at the same time and takes the first answer. It also plans during the first screenshot and asks one question where it asked two before.
- With Gemini, a question about what is on screen is usually answered from the first screenshot.
- After opening a website in the browser in front, Seadive goes on as soon as the page is there, not after a fixed time.
- The settings offer only the Gemini models that are worth choosing. The list comes from Google and has the newest model of each kind, without those that Google is replacing.
- If the Gemini model you chose is slow or has reached its limit, the settings say so.

## 0.3.8

- Gemini should be several times faster. It now works like Claude, ChatGPT and the local models: it plans the task once, opens apps and websites without asking, reads windows as text and can do several steps per reply. Before, every click and key was a request of its own with a large screenshot.
- With Gemini, *Automatic* is now Google's fastest model, and it thinks as little as possible.
- If a Gemini model is busy or slow, Seadive asks the next one too and takes the first answer. Before, it could wait for minutes without a word.
- In *Auto* mode with Gemini, Google's own list of risky steps no longer counts. Seadive asks before it changes something, as with the other models.
- Gemini and ChatGPT answer a little sooner: the connection stays open between the steps.
- Every step is shorter with every model: screenshots take a third less time, and those that nothing looked at are gone.

## 0.3.7

- Gemini answers faster: *Automatic* reasoning is low, as with Claude and ChatGPT, not Gemini's own default, which is high.
- Gemini gets sharper screenshots, so that it can read small text.
- Reading a long page takes fewer steps: Seadive scrolls most of what is in view at a time, in small lists less.
- *Delete key* in the settings removes a stored Claude, ChatGPT or Gemini key from the keychain.

## 0.3.6

- Gemini no longer stops after the first step: it gets each screenshot as PNG, the only kind it accepts there.
- The settings list the Gemini models of your key, new ones included, and say so if Google does not accept the key.

## 0.3.5

- macOS no longer asks for Screen Recording again and again while the settings are open.
- After an update, *Turn on* replaces the old switch in System Settings, which was on but did nothing.

## 0.3.4

- One line in Terminal installs Seadive, without the detour through System Settings.
- While you speak, the bar follows your newest words when they are longer than the bar.
- Steps start sooner: Seadive reads a window once for each decision, not up to three times.
- The pointer looks like the icon: the same arrow dives to where Seadive acts, with a label in the colors of the sea.
- The About window shows Seadive's icon, version and license when the app is started from its source code.

## 0.3.3

- The menu bar says Seadive, not Python, when the app is started from its source code.

## 0.3.2

- Seadive is open source under the GPL-3.0 license.
- The bar has a new look: more room, one round button at the end, and the sea along its edge.

## 0.3.1

- Seadive looks for new versions in its public repository.
- Anyone may use the app for free. See the license.

## 0.3.0

- HAI is now called Seadive, with a new icon, new colors and an orange pointer. Settings, records and keys from before stay in use.
- macOS sees a new app, so it asks once more for Accessibility and Screen Recording.
- Questions that the app in front cannot answer, such as "what events are happening around me", are looked up on the web.
- After a search inside an app, Seadive opens the closest result instead of stopping at the list.
- Seadive no longer types when no text field is selected, and no longer hides a side panel it needs.
- Seadive stops and says so after five guessed steps that lead nowhere.

## 0.2.0

- Seadive.app runs on its own, without Python or the project folder.
- The first start shows what is missing: Accessibility, Screen Recording and a model. Seadive can start LM Studio's server and download the model.
- Screenshots of tasks are deleted after a week. The settings offer a day, a month or never.
- Claude and ChatGPT can be used instead of a local model, with your own key.
- The keys for Claude, ChatGPT and Gemini can be entered in the settings and are kept in the keychain.
- Seadive looks for new versions and says so in the settings. It never installs anything by itself.
- After a crash there is a report on this Mac. Nothing is sent.
- Reasoning can be set for each kind of model.
- "Close", "quit", "minimize" and "hide" go through macOS and are checked afterwards.
- The bar and the chat have a new look, and the bar is ready for the next task when one is done.
