# Changelog

All notable changes to Kiwibro are documented here.

## [Unreleased]

## [3.2.0] - 2026-12-12

- The home screen shows recent chats with short previews. Open Notes or Memory to see saved items. Switching chats keeps unsent text separate in the current tab.
- Find messages with Ctrl+Shift+F, jump to a question or branch from an answer. Opening a chat loads the newest 16 turns. The full conversation remains available for export.
- Long-chat recall quotes the passage containing matching terms and can recover the answer to an older question. The context budget accounts for caller guidance and calibration before adding excerpts.
- Model warm-up and chat share the thinking controls. Automatic page checks wait until the end of the turn unless you ask for an immediate render check.
- Branches carry the activity ledger through the chosen reply. Global search and home previews leave out private chats.


- Basil-1B runs as a helper model. Its checkpoint folder is found beside the GGUF models, started by the direct engine in a private CPU PyTorch environment (`scripts/install_basil.sh`, `scripts/basil_server.py`) and spoken to through the same OpenAI-style endpoint as llama-server. Thinking is off unless asked, it takes no tools, and deleting it in Models removes the whole folder.
- Native packs can declare a checksum-bound speculative draft (`dflash`, `dflash2`, `eagle3` and related types). Kiwibro starts without the draft when the server fails with it and reports its state in `GET /api/mind`.
- Tool calls in a correction round that only asks for more words are dropped, so a small model cannot rerun finished work and change it.
- Added `scripts/mind/fit_qwen35.py` for LoRA tuning of Qwen3.5 trunks on the agent curriculum. The Qwen3.5-2B Swift experiment and its measurements are in `docs/MIND-CANDIDATE.md`.
- Native Kiwi Mind now loads in the background when the app reopens with no helper models installed. Automatic tool selection waits for the user's request before prefilling.
- Long native chats use source-labelled excerpts when older messages would take several model calls to summarize. The app keeps the active tool exchange together and can retrieve exact earlier details from the full local transcript.
- Native Kiwi Mind keeps the prompt it has read. Its one slot holds the tool block and the thinking switch at the top of the prompt, and a request that changed either read all ~3,200 tokens again (96 s and 112 s before the first word on the laptop CPU). Kiwibro now tracks what the slot holds: Think on `auto` keeps the switch of a warm model unless reading again is cheap (a working turn may still turn unasked thinking off), and small talk keeps the tool block with tools switched off for that reply. In a live replay the working turn after a greeting reused 97 % of its prompt, against 0 % before, and a personal note that had taken 121.7 s was answered in 24.6 s.
- Scheduled prompts. The new `schedule` tool keeps a prompt with a time (`in 20 minutes`, `at 09:00`, `every 2 hours`, `daily at 09:00`, `every Monday at 09:00`, or a date) and Kiwibro runs it in the chat it was asked in, one at a time and never while a reply is being written, with a desktop notice when the answer is there. A scheduled run cannot ask for approval and cannot create or change scheduled prompts. `GET /api/schedules` lists them; `PATCH` and `DELETE /api/schedules/<id>` pause, resume and remove one.
- The trained memory expert now also works beside the native Kiwi Mind engine. Memory notes are written by the 0.6B expert on two CPU threads and no longer take the main model's only slot, and the expert waits while the main model is answering. Models can download it with the native pack installed (`POST /api/mind/download?target=memory`), and `GET /api/mind` and `/health` report it.
- A sum that a turn itself wrote into a file or a command is no longer enforced as the answer. Asked to "create quiet.py with the line `x = 41 + 1`, run it and say what it printed", Kiwibro used to correct the model towards "42", and the reply then reported output the program never printed.
- The `component` tool keeps its undo copies in the running app's own data folder. It used the default folder, so an instance started with `KIWIBRO_DATA_DIR` (and the tests) wrote undo records into the user's real data. The test suite now points the default data folder at a throwaway one before Kiwibro is imported, which also stops test tasks from landing in the real `tasks.json`.

## [3.1.0] — 2026-11-16

- Kiwi Mind manages three independently verified model packs. Spark X2.6 4B keeps its
  automatic LoRA skills and vision. The earlier trained Kiwi Mind 2.0.1 Qwen3 pack
  supplies a lazy text fallback. The new Qwen3 0.6B memory expert runs in the background.
  Models offers a full-stack download and individual downloads.
- The memory expert was trained with rank-8 LoRA on Colab and exported at Q4_K_M. Across
  60 held-out transcripts it recovered 39/51 expected facts versus 25/51 for stock Qwen3
  Q8_0. It wrote no memories on 24 negative cases. Median warm extraction fell from
  1.46 s to 0.45 s on the same CPU runtime.
- Added code and data workflow classifiers trained on Colab CPU. The combined four-head
  bundle is 70 KB and took 0.64 ms p95 for warm inference in the local benchmark.
- Workspace search ran about 5× faster over 3,500 files, and Python semantic recall ran
  about 5.3× faster over a warm 240-message workload. Fixed-action retries skip a Spark
  routing request when the skill is already known.

## [3.0.1] — 2026-11-16

- Added browser navigation with real tab history, numbered links, destination checks, and guarded Chrome rendering for public JavaScript pages.
- Fixed the low-poly Three.js scene's dance and walk-to-hug choreography. Supported prompts with a named HTML file can write and check it directly. Render checks verify actor motion for these scenes.
- Bounded recovery from truncated writes, kept dependent tool calls in order, and added direct execution for standalone calculations and dictated notes.
- Grounded automatic memories in user messages and made note appends transactional. Expanded physics references with sourced free-fall and uncertainty-principle entries.
- Bundled two advisory classifiers trained on Colab CPU runtimes. They suggest browser navigation and 3D workflows and run locally without a model server. Updated **How it works** with their scope and evaluation, the model lineage, and the active runtimes and artifacts.

### Added

- **A small helper model for the background work.** Memory notes are now written by Qwen3 0.6B
  (Q8_0) in a second llama.cpp server of its own, on
  two processor cores at low priority, so the graphics chip and Kiwi Mind stay with your reply.
  The file `Qwen3-0.6B-Q8_0.gguf` goes in the models folder (a download of `Qwen/Qwen3-0.6B-GGUF`
  in *Models* lands there). The server starts with the first note and ends with Kiwibro or
  after five idle minutes. A memory note waits until no reply is being written and gives way
  when one starts. Measured on 30 test chats, Kiwi Mind's own memory pass stored nothing (it
  answered the chat instead), while the little model found 21 of 34 facts. Summaries of long
  chats stay with Kiwi Mind: the little model's were faster but copied the chat and slipped
  into the first person. Without the file, or if
  the server does not start, Kiwi Mind writes the notes as before and the log says so once. A
  helper model you chose still takes them. Replies, routing and titles stay with Kiwi Mind.
  The little model gets its own memory prompt (plain lines with worked examples), and the app
  keeps only lines that are about you and name nothing you did not write. `GET /api/mind` and
  `/health` show it under `little`: available, running, pid, port.
- **Kiwibro looks at the page it made, and `/goal` keeps going until it is right.** Before a
  turn that wrote or changed an HTML page ends, the page is opened in headless Chrome and
  checked: script errors (with the page's own line number), files that are not there, a blank
  or one-colour picture, text left unfilled, a kit's "not understood" notice, and for a request
  that names motion whether two pictures two seconds apart differ. Kiwibro says what it found in
  its own words, the model gets a round to fix it, and the page is looked at again, three looks
  at most. A reply that claimed the page was done before the look is taken back. A finished kit
  that passes ends with "It is good now" and the kit line; one that fails is made again by a
  second `component` call with the same name and folder, which may overwrite that page (no other
  existing file is ever overwritten). Colour blanks of the four new kits are checked when the kit
  is used: a hex code, an `rgb()`/`hsl()` form or a CSS colour name is kept, anything else
  ("sky", "dark") is replaced by the blank's default and the result says so.
  A page written by hand in a turn that made a plan ("write a file box.html yourself…") is
  looked at too. The new tool `look_at_page` saves the picture to `screenshots/` and shows it in the step.
  A message starting with `/goal` allows eight looks, adds a phone-width render and asks the
  vision model whether the picture shows the goal; for work that is not a page it parses the
  files again and asks the model to check against the goal up to three times; the turn ends
  with one line of what was checked and what still fails, leaving out a page an earlier line already reported. Typing `/` in the message box offers
  the command (Tab or a click completes it) and the message shows a Goal mark. Four more kits
  (`web/object-3d`, `particles-3d`, `chart-3d`, `animation-2d`), a three.js page recipe and
  a three.js knowledge file went in with it: 75 components, 49 tools.
- **Kiwi Mind 3.0: an eighth skill, see, and vision layers.** A picture in a message is
  answered under the see skill. Kiwi Mind reads pictures itself through an image encoder
  (CLIP ViT-L/14) that ships in the pack, so no separate vision helper is needed.
- **Every new chat gets a temporary folder of its own.** Its files no longer pile up in
  `~/Kiwibro`; the system clears temporary folders when the computer restarts, and a chat
  whose folder is gone gets an empty one again. Older chats keep their folder, and the setting
  `workspace_mode` (`temp` or `folder`) lets new chats use the Settings folder as before.
  Two endpoints for a folder picker: `POST /api/workspace/set` (pick a folder or go back to the
  temporary one) and `GET /api/workspace/folders`; a chat can also be made with a folder
  already chosen. The folder name under the chat is a button: it opens a picker to choose
  another folder or go back to the temporary one, also before the first message, and
  Settings > Workspace has "New chats start in".
- **A long step no longer looks stuck at "Thinking".** While Kiwi Mind writes a tool call (a
  whole page of code can take minutes on the laptop) the status line now says what it writes and
  how far it got ("Writing kiwitree.html · 84 lines"), and every step shows its seconds from the
  fifth on. A call whose text starts repeating itself (lines that differ only in their numbers,
  40 in a row) is cut off and tried again with sampling against repetition; until now the loop
  guard only saw text that reached the chat, so such a call ran to the token cap (4,000 tokens,
  five minutes, in the chat that found it). A call cut off by the reply length limit is told so,
  instead of "each edit's new must be a string", which had it send the same long call again.
- **Repeated failures pause only the tools that failed.** Six failed calls in a row used to pause
  every tool for the rest of the turn, so after six guesses at a component that does not exist the
  `write_file` that finally made the page was refused too. Now only the failing tools are paused,
  and the model is told it may do the step with a different tool.
- **A finished kit runs only when the request asks for what it makes.** Asked for a kiwi walking
  to a tree, the 2D animation kit drew bouncing balls and the turn called it done. A finished kit
  whose phrases the request does not say is now refused, and the model is told to write the page
  by hand.
- **Music and terminal apps from one request.** Two new kits: `web/music` composes and plays a
  looping piece (drums, bass, chords and melody in lo-fi, ambient, chiptune, house or piano, in
  the key and tempo asked) with a step grid, mutes, a new-variation button and a WAV download;
  `code/tui-app` is a Python curses app with list and detail panes, live filter, sort, help and
  tests. "Compose" now counts as asking for something to be made.
- **The 3D scene hugs and takes any sky colour.** "A kiwi walking towards a tree and hugging it,
  sky purple" now finds the scene kit: "walking towards" walks, "hugs it" leans into the last
  thing named, and a sky can be any colour, in words or hex.
- **A page whose code shows as text is caught.** A write of an HTML, SVG or XML file whose first
  tag lost its `<` gets it back, and the page look reports code that shows as text on the page
  instead of saying nothing is wrong.
- **The folder picker offers the folders you used lately.** Above the folder list, up to five
  recent folders (the name, and the folder it sits in) choose with one tap or Enter. Folders
  that are gone, temporary chat folders and the chat's own folder are left out; the Settings
  folder comes last. New endpoint `GET /api/workspace/recent`.
- **What Kiwibro makes shows up in the chat.** A page, drawing, picture, video or sound
  file that a turn writes appears under the reply. A page runs in a sealed frame that loads
  its own files and four public script libraries (enough for a three.js scene) and nothing
  else; nothing plays by itself and a large file is listed instead. The folder the chat
  works in stands above it with its git branch. Code has a copy button; a file has Open,
  Show in folder and Copy path, under the same rules as the `open_path` tool.
- **A knowledge base of its own.** About 2,000 short entries on 24 topics (AI, programming,
  Python, JavaScript, HTML and CSS, SQL, git, the shell, Linux commands, networking, maths,
  physics, chemistry and the elements, biology, astronomy, geography and the countries,
  history, language, units, everyday facts) ship as read-only text: half a megabyte, with a
  hard limit of 200 MB. Code looks a question's subject up before the model answers and when
  a web search finds nothing. A strong match is handed to the model; anything less adds
  nothing. No new tool, and it works without the internet.
- **Ready parts: a 3D scene kit (`web/scene-3d`).** One call writes a finished three.js page
  from plain lines such as "kiwi walks to tree": 67 things (animals, people, vehicles, trees,
  buildings, shapes), walking, running, flying, driving, following and orbiting, four skies
  and seven grounds. The page needs no build and no server and shows itself in the chat; a
  later change is one edited line. A word the kit does not know is shown as a labelled box
  and named on the page. A part can now list `unless` phrases, so "3D printer" calls for nothing.
- **How it works: "Training data" and "Training" stops.** Where Kiwi Mind's 6,673 lessons came
  from, and how the base model was trained, squeezed to IQ2_M and given its skills, each with a
  figure and the numbers behind it.
- **Flowchart kit.** `ui/flowchart`: the model fills in steps and links, and plain
  JavaScript lays the chart out in layers and draws it as SVG, with decisions and loops.
  "Draw" now calls for a kit the way "make" does.
- **How it works: "Shown in the chat" and "Knowledge base" stops and a LoRA figure.** The Adapters figure now
  shows the frozen table and the two thin tables that are multiplied and added to it.
- **Ready parts, chosen by code.** The component library grows from 38 to 68 kits and recipes:
  dashboards, data tables, charts, dialogs, galleries, navigation and settings screens, API
  clients, scrapers, Node servers and tests, Docker files, CSV and JSON tools, and recipes for
  fixing a bug, failing tests, a review, a refactor, reading a page, news, a price check, an
  email, a report and a summary. Each part lists the phrases that call for it. Kiwibro matches
  your message against them before the model writes and names the fitting kit, or the steps
  of the fitting recipe, in the turn's note, so the model starts from working files instead of
  a blank page. A kit is offered only when the message asks for something to be made, and two
  parts that fit equally name none.
- **Exact answers about text.** How many letters, words or characters a quoted text has, how
  often a letter occurs in a word, and a word spelled backwards are worked out by code and
  handed to the model, the way sums already are.
- **How it works: a "Ready parts" stop.** On wide screens the figure now stays beside the
  text, and the notes under the hood are grouped into the model layer and the app layer.
- **Kiwi Mind: Kiwibro's own model.** Kiwibro now thinks with a model stack of its own: one
  4-bit model (Qwen3-0.6B, trained on the grid it is stored in), seven skills it swaps by
  itself (chat, web, code, terminal, computer, tools, write) and a control head that picks
  the skill for each message. It runs on the CPU in WebAssembly, starts and stops with
  Kiwibro and needs about 1 GB of memory. The pack (under 500 MB) is fetched once from Hugging
  Face (`yunusemrejr/kiwimind`); `scripts/mind/train.py` is the whole training run.
- **Helper models.** The model picked in the header is now a helper. Kiwi Mind decides which
  tools to use and answers everyday requests itself; when its control head marks a request
  as heavy and a helper is selected, the helper writes that answer. *No helper* is a valid
  choice. Until the pack is there, the selected model answers as before and the chat says so.
- **Kiwi Mind 2.0: a skill per turn, an action unit, sessions in the training.** Every turn
  of a conversation now runs under its own skill and keeps what was computed, so a change of
  subject no longer recomputes the upper layers (2 to 6 seconds before). A second small
  network, the action unit, reads the same state as the control head and tells whether the
  reply to come should be a tool call. The model was trained again on new conversations:
  sessions of several turns, bad replies put right and real first messages from open data
  sets, each with the notes Kiwibro really adds to a turn. Packs from before 2.0 keep working.
- **Heavy requests reach the helper again (pack 2.0.1).** In the 2.0 pack the control head's
  "this request is heavy" score had gone silent: of 65 heavy requests that were held back it
  named 2, so a helper only wrote after an answer was turned down. The score is now a small
  unit of its own inside the head, trained on what the running engine computes for 2,200
  real first messages that a larger model sorted into heavy and light
  (`scripts/mind/heavy.py`). On the held-back requests it names 50 of the 65 heavy ones and
  19 of the 402 light ones. The seven skill scores are unchanged.
- **Measuring what fills the disk.** A new read-only tool, `disk_usage`, measures the folders
  and the files written today, this week or this month. A question about what takes up the
  space is answered from that measurement first, also as a short follow-up to a question
  about the disk, and is no longer sent to a web search. A finished measurement answers the
  same question again for ten minutes, as long as the free space has not moved by more
  than a quarter of a gigabyte, and says how old it is, so a follow-up does not walk the
  folder again.
- **A stuck Kiwi Mind hands the turn to the helper.** When you turn an answer down, or two
  corrected attempts fail, the helper model you selected writes the rest of the turn, tools
  included. The answer you turned down is set aside so that it is not copied again. For a
  question about this computer, Kiwibro first repeats the measurement that answer was
  written from, and the helper is told to take its figures from tool results only, so the
  new answer comes from new figures.
- **A reply that says itself again stops at its first copy.** A helper model that restated
  a long measurement over and over, with small changes each time, wrote until its output
  limit, for minutes. Kiwibro now sees a reply that has begun to say the same thing for
  the third time, stops the model and keeps what it said first.
- **An announced step is taken.** A reply that ends with "I'll check..." and no tool call
  gets a corrected attempt, and Kiwi Mind's corrected attempt starts as a tool call.
- **Notes sent while Kiwibro works** are answered in the same turn.
- **Checks.** `scripts/mind/parity.py` runs a pack's engine against the model it was exported
  from. `scripts/replay.py` selects the run's model for real, can attach a helper in the
  middle of a scenario and records who wrote each reply.
- **Safe copy.** *Work in a safe copy* takes a folder and lets Kiwibro work in a copy of it:
  its own browser, a sandboxed terminal without network, and nothing outside the copy. Each
  step is recorded in git. The real folder changes only after *Review changes* has shown
  what changed, where, and the git command that puts the old files back, which Kiwibro
  tries out on a scratch copy first. Files deleted in the copy are never deleted for real:
  the `rm` commands are handed to you.
- **Components.** A library of 38 ready parts (web pages and apps, Python, Node and Bash
  starters, a GTK app for Ubuntu, scripts, and recipes for browser and desktop chores) that
  every model can search and use with the new `component` tool, so its work does not start
  from a blank page.
- **Session ledger.** Every step of a conversation stays stored in full. After older turns
  are summarised, a short index of what was asked, which files changed, which commands ran
  and which pages were read stays in view, and `recall("step 14")` reads a step again word
  for word.
- **Without internet.** Kiwibro notices a lost connection within seconds, tells the model,
  and web tools fail at once with a plain message instead of timing out. Kiwi Mind, files,
  notes, memory and documents work as before. A reply that needed the web then starts with
  "No internet connection, so I could not look this up. What follows is from memory and may
  be out of date.", and citation marks that point at no source are removed.
- **Checks on what the model wrote.** A file Kiwibro writes is parsed right away (Python,
  JSON, TOML, shell, JavaScript; nothing is run). If it does not parse, the model is told
  the line and the reason so it can repair the file, and a file that is still broken at the
  end is named under the reply by Kiwibro itself. A tool call that arrives damaged is not
  run: the model is asked to make it again. And when a reply talks about a file you named in a
  step where no tool ran ("Done, I removed notes.txt"), Kiwibro adds its own line: "Checked by
  Kiwibro: nothing was read, changed or removed in this step."
- **How it works, under the hood.** Each of the ten stops now names what is behind it, in
  two columns, model layer and app layer: quantization-aware training, LoRA skill
  swapping, the control head (the gating idea of a mixture of experts), the KV cache and
  prefix caching, retrieval before generation, full-text search, the sandbox.
- **Kiwi Sense helpers.** Five tiny trained deciders read every message before the model,
  in a few milliseconds and the same way for every model: its language, what it wants
  (intent, web, time, topic, whether it says something worth remembering), its time
  phrases and demands, whether it follows up or changes topic, and which saved memories
  and notes bear on it. They ride in `sense.bin` and run in the WebAssembly core and its
  Python twin.
- **English only.** A message that is not in English gets a short reply, written by code,
  asking for English and naming the language it reads as. Quoted words, names, code and
  links inside English messages pass. A new *English only* switch in Settings turns it off.
- **Dates worked out, demands passed on.** "Last week", "since March", "3 days ago" are
  turned into real dates in the turn's note, with what the answer must honour ("3 bullet
  points", "under 100 words").
- **Topic switches.** A follow-up, or another question on the same subject, is looked up
  together with the exchange before it; a new topic is marked only when it is plain, so the
  model answers it on its own. Memories that only share a
  word with the message, and facts from hypotheticals or passing moods, stay out.

### Changed

- **Kiwi Mind 3.0: a new base model.** Kiwi Mind is now Spark X2.6 4B, fully fine-tuned on
  Kiwibro's own practice conversations and stored at IQ2_M, in place of Qwen3-0.6B. It runs on
  llama.cpp instead of Kiwibro's own WebAssembly engine.
- **Kiwi Mind writes a route before every reply.** A three-word route (skill, light or heavy,
  say or act) opens each reply. It replaces the control head and the action unit.
- **Packs before 3.0 keep working** on the old engine; the app picks the engine by the
  installed pack.
- **Lighter app window.** The window's private Chrome profile is started with a 64 MB cap on
  its page cache and without Chrome's own on-device model downloads, which had grown the
  profile past 200 MB.

### Fixed

- **Hard tasks that stopped halfway.** Commands now find programs installed per user (Node
  under nvm, `~/.local/bin`, cargo, go, bun, deno, pnpm), and a missing program is named once
  instead of being retried. A tool call that was written whole is run even when the reply
  then ran on to its length limit; before, the one right call of a turn could be refused. A
  read with stray characters after its arguments runs. A whole-file write that shrinks a file
  to a stub is flagged. A turn that reaches the tool limit says what it changed and how to go on.
- **Ready parts forgive small slips.** A value the kit has no blank for is left out and named
  instead of refusing the kit; a list of lines or a number is taken as text; looking at a kit
  says that nothing is written yet and gives the call that writes it.
- **A finished page is left alone.** When the 3D scene kit has written its page, the turn ends
  there and Kiwibro says so itself; a small model used to go on reading, patching and running
  the finished page for minutes. In a turn with more steps to do, calls that read, run,
  rewrite or remake that page are refused.
- **Changing a page made earlier.** A later message in the same chat ("make it night") comes
  with the one call that changes the page, so the model edits a line instead of reading the
  whole file or making a second page. Kiwi Mind's first reply is opened as a tool call when
  the message asks for something a ready kit makes.
- **Starting a chat stays fast with temporary folders.** The instructions no longer carry the
  chat's own folder path, so a new chat reuses what the model has already read.
- **"Search for…" searches before anything is written.** A message that asks for a search,
  or for news, is searched by Kiwibro before the model writes a word, and the model is
  told to answer only from the results. Small models used to answer first from memory
  and made up whole bulletins.
- **News comes from dated news feeds.** News questions read Google News and Bing News with
  the window the message gives ("today and yesterday only", "this week"), one copy per
  story, newest first, grouped under Today and Yesterday with outlet, time, link and the
  feed's own first sentence. A plain news request gets that bulletin as the reply, word
  for word; a request for more (a summary, an explanation) gets the model's answer with
  the real list under it. A quiet day widens to the past 24 hours and says so.
- **Closing the window stops the model.** When no Kiwibro window is open (it said it was
  closing and did not come back within 15 s, or it went silent for 3 minutes), the local
  model server is stopped once it is idle and its memory is freed. It starts again with
  the next message. A reply or memory pass still running is never cut off.
- **Memories and notes are saved readily, whatever the model.** "Remember…", "could you
  remember…", "don't forget…", "save this to your memory", standing wishes ("keep answers
  short from now on"), moves, things learned, owned and spoken, and facts about people
  the user names are saved before the reply. The model's memory pass now saves what the
  user says about themselves unless it is clearly passing. Dictated and titled notes
  ("note titled Groceries: …") and "make a note about X" are kept even when the model
  only writes the text.
- **"That's wrong", "those are old", "no, the one about…" do the request again.** A message
  that turns the last answer down is no longer searched for by its own words ("all wrong"
  used to find a TV series). The request before it is done again: a news request lists
  stories that were not shown, a message that says what was meant keeps the subject and
  adds what it names, and the answer that was turned down is not shown to the model again.
  A message with a question of its own ("no, mine is washed already, what then?") is
  answered as asked, so reading a normal message as a complaint by mistake starts no
  search. Typos in the complaint are read ("wrng", "serach agian").
- **Questions about this computer are answered from what is there.** "How many files are
  on my desktop", "which one is the biggest", "what CPU and how much RAM do I have", "how
  much free disk space": Kiwibro looks first and writes the count, the file or the part
  from the result's own figures, without asking the model, which used to answer with
  instructions or made-up numbers. Anything more than the figures ("is that enough for
  games?") still goes to the model with the result. Free space is that of the disk the
  home folder is on.
- **An answer has to come from the sources.** After a search, names, numbers and dates
  found in no result are sent back once; if they are still there, they are removed, and
  when nothing is left the stories or facts are shown as the sources give them, or the
  reply says it was not found. A reply is never empty and never a fill-in template: a
  greeting answered with one gets a plain greeting.
- **A saved fact is the answer to a question about it.** "Where do I live?", "what's my
  dog's name?": if the reply leaves out the saved fact, the model is shown it once more,
  and after that Kiwibro says it ("From what you told me: you live in Bursa").
- **"As one paragraph" gives one paragraph**, lines a model repeats word for word are kept
  once, and an answer given earlier to another question is not given again.
- **A note Kiwibro kept for you is confirmed in the tool's own words** ("Added to note
  “Packing”: sunscreen."), instead of asking the model for a sentence it sometimes got
  wrong.
- **A bracketed stand-in is never the answer.** "Here is the summary as one paragraph.
  [One coherent paragraph summarizing…]" used to reach the screen. A bracketed sentence
  that stands where the answer should be is now asked for once more and then left out,
  and a second attempt that kept the form and lost the substance ("The answer is.") is
  replaced by what the sources say. Links, code and "[Reuters]" after a Reuters story pass.
- **"Are they at the same commit?" is answered from git.** A question whether a checkout
  matches its remote ("is my repo in ./site up to date with origin?") runs the read-only
  compare first and is answered in its figures: the same commit or not, how many commits
  ahead or behind, the last local commit, and uncommitted files.
- **Weather comes from forecast data.** "What's the weather in Izmir" is answered from
  Open-Meteo's figures for the place (now, and three days), with the source and its time.
  Weather pages keep their numbers in scripts, so a search left the model guessing. Only
  the place name is sent; if the service does not know a place by that name, the web
  search runs as before.
- **Kiwibro's own searches read the pages.** When Kiwibro searches before the model writes,
  it now opens the three best results and passes on the passages that bear on the question
  (9 seconds at most). The step existed but was never switched on.
- **How it works: checked answers.** A ninth stop shows how a draft is compared with what
  was found. The KV cache and retrieval texts now say what the code does.

### Checks

- `scripts/replay.py` replays made-up conversations (`tests/replay/scenarios.json`) against
  a test instance, with the helpers on or off, and saves every reply for reading side by
  side. `scripts/detectors.py` counts what the complaint and news readers catch, miss and
  read wrongly on three sets of made-up messages (`tests/data/messages`), and how many
  wrong readings would start a search.

### Safety

- **Kiwibro's own code, start-up files and credentials stay protected inside a working
  folder.** A chat working in `~/.config`, `~/.local` or a `~/Desktop` that holds the
  Kiwibro checkout could write log-in scripts (`~/.config/autostart`, `systemd --user`
  units, `~/.local/bin`) or rewrite Kiwibro itself, which restarts onto changed code.
  These places are now judged before the workspace and refused, and the sandbox mounts
  them read-only (credentials hidden) on top of the writable folder. The workspace
  setting refuses them too.
- **Removals and bulk edits.** Removing or rewriting files that are only known when a
  command runs (`ls | xargs rm`, `find … -exec sed -i`, `sed -i … $(git ls-files)`) asks
  first; a glob counts every file it matches, and an in-place edit of more than 20 files
  asks; `mv` into `/tmp` counts as a removal (commands get a private `/tmp` that is thrown
  away); removing a file larger than an undo copy (20 MB) asks; more than 24 removals or
  120 file changes in one chat within an hour ask, so a long unattended session cannot
  spread a spree over many turns. Autonomous mode refuses all of these.
- **Every route to a mass change asks.** One command that changes or removes more than 20
  existing files asks however it gets there: brace ranges (`rm f{1..30}.py`), several small
  globs, a loop, `truncate`, `tee`, `ln -sf`, `yq -i`, Ruby one-liners (`ruby -pi`,
  `File.delete`), inline code that rewrites files it lists, `zip -m` and `7z -sdel` (which
  delete their inputs), scripted `vim`/`ex`/`ed` edits, `xargs -I{} sh -c 'rm {}'` and
  `git rm -r`. A symlink is judged where it is made, so `ln -sf … ~/.bashrc` is refused
  instead of passing as a write into `/tmp`. Making new files never counts.
- **Commands can be undone.** Before a command runs, the workspace files it will change or
  remove are checkpointed (`rm`, `sed -i`, redirects, `mv`, `truncate`, and the working
  tree before `git reset --hard`, `git checkout .`, `git restore`, `git clean`), so
  `undo_changes` puts them back.
- **"Allow in this chat" covers one kind of step**, not the whole tool, and is never offered
  for a step that can destroy data or that a breaker or prompt-injection warning escalated.
  Before, allowing one `kill` let every later risky command of that chat run unasked.
- **Approved removals stay in the sandbox.** An approved high-risk step leaves the sandbox
  only when it has to (`git push` needs `~/.ssh`); removing a workspace folder, `git reset --hard`
  and other workspace-only steps run confined.

## [3.0.0] — 2026-11-10

Kiwibro runs models itself, watches every reply with a second small model, keeps a
notebook, and explains itself. The LM Studio API is gone; LM Studio's downloaded models
are still found and used. Covered by unit, API and browser tests, and tried by hand on
0.8B to 1.2B models through the llama.cpp build LM Studio installed.

### Added

- **Kiwi Sense** (`kiwibro/sense`, `steer.py`): a reading model that runs beside whichever
  language model is loaded. The core is WebAssembly (`static/sense/sense.wasm`, 9 KB) with
  static word-piece embeddings and a trained sentence probe (`sense.bin`, 2.7 MB); the
  server runs it through `wasmtime` when that package is installed and through a
  bit-identical Python twin otherwise, the browser always runs the WebAssembly. It reads
  each sentence of a reply in under a millisecond and `steer.py` checks it against the
  facts of the turn: speaking as another assistant or as the user, denying a tool that is
  available, claiming work no tool did, promising work and stopping, thinking out loud,
  answering the previous question, looping. A wrong opening is cut off while it streams;
  the model gets one corrected attempt and, failing that, the wrong sentences are removed.
  What a model needed correcting for is kept per model and rides as a standing reminder.
  Switch: Settings → Behaviour → Kiwi Sense.
- **Kiwibro does it itself.** What code can do for certain is not left to the model. Sums
  and unit conversions in a message are calculated first and handed over, and a reply
  with a different number is redone. When a model only talks about searching or about
  saving a note, Kiwibro makes the search or saves the note and says so under the reply.
  A message with several questions is checked for a skipped one. A reply that repeats
  your words as its own (“My dog is named Biscuit”) is turned round, an answer the model
  gave twice in a turn is shown once, and `<answer>`-style wrappers are removed.
- **More is remembered without the model's help**: birthdays, the names of your people
  and pets, where they live, children, allergies and health conditions, one favourite
  per thing. A question about yourself is answered from memory, not from the web.
- **Models panel**: what is on this computer with disk use and memory fit, delete with the
  space it frees (Kiwibro's own models; LM Studio's are removed in LM Studio), Hugging Face
  search and resumable downloads checked against sha256, and the installed engine builds.
- **Engine installer**: one click downloads the official llama.cpp release build for the
  machine (Vulkan or CPU), verifies its sha256 and unpacks it into
  `~/.local/share/kiwibro/runtime`. Nothing is downloaded or run without that click.
- **Notes**: a notebook (`notes.py`, the `note` tool, the Notes panel). The agent saves,
  appends to, reads and searches notes; the notes closest to a message ride in its context
  note; you write them too, in Markdown with tags and pins. Private chats neither read nor
  write notes.
- **Recall by meaning**: when no word of a question matches, memories, notes and the
  compacted part of a long chat are searched by meaning ("what's my wife's name" finds
  "married to Selin"; "that dairy shop" finds the exchange about the cheese place).
- **Adapters adjust themselves**: when a reply goes wrong with a task adapter on, the same
  request first runs again without it. Right without it counts against the adapter: half
  scale after two such replies, off after four, forgotten after 30 days. The Models panel
  lists adapters with their tasks and strength, with Restore and Delete. The task is also
  read by meaning when a message uses no task word.
- **How it works**: eight animated figures in the app (the big picture, tokens and the
  context window, the KV cache, tools, compaction, memory and notes, Kiwi Sense, adapters)
  and a box that runs the real Kiwi Sense in the page.
- **Maths** in replies: `\( … \)`, `\[ … \]`, `$…$` and `$$…$$` render as MathML.
- **Home screen and sidebar places** for Notes, Memory, Models and How it works; a new
  mascot and a palette taken from the kiwi fruit.

### Changed

- **One engine.** Kiwibro starts llama.cpp itself for every model (the former "optimized
  engine" is the only one). A model server you run yourself can be attached by address.
  `KIWIBRO_LMSTUDIO_URL`, `KIWIBRO_LMSTUDIO_TOKEN` and `KIWIBRO_ENGINE` are replaced by
  `KIWIBRO_SERVER_URL` and `KIWIBRO_SERVER_KEY`.
- **First run** is two visible steps, Install engine and Get a model, instead of an
  offline notice.
- **Web search**: a follow-up query that points at the conversation ("how old is he") is
  completed with the name it points at before it leaves, and merged results lead with the
  one that answers the question by words and meaning.
- **Identity prompt**: Kiwibro is the assistant, never the user and never the engine
  underneath; memories in the user's own words are told about the user.
- `remember` refuses what the user neither asked to keep nor said about themselves.
- An empty turn is asked once more and never ends empty.

### Removed

- The LM Studio API client, LM Link listing and the engine switch.

## [2.6.0] — 2026-11-10

Task adapters, Kiwibro's own model and runtime folders, and an engine that lets go of the
model when nothing is asked of it. Covered by unit tests; not yet measured on a live model.

### Added

- **Task adapters** (`adapters.py`, optimized engine). LoRA adapters (GGUF files with
  `general.type = adapter`) placed in `~/.local/share/kiwibro/adapters/` (or
  `KIWIBRO_ADAPTERS_DIR`, or next to the models) are loaded with every base model they fit
  — same architecture, and the base model the adapter names — at scale 0
  (`--lora … --lora-init-without-apply`). Each request then switches on the adapter for
  the task the user is on (code, math, writing, summarize, translate, research; llama.cpp's
  per-request `lora` field). The task is read from the message; a follow-up without a signal
  of its own keeps the previous task, so the adapter — and the chat's KV cache, which
  llama.cpp clears when the adapter changes — only changes when the task does. What an
  adapter is for comes from a sidecar `<file>.json` (`{"tasks": ["code"], "scale": 0.8}`,
  `"*"` = always on) or from its name; one of unknown purpose is never switched on. A model
  that does not start with its adapters starts without them. `GET /api/engine` lists the
  adapters found and the ones each running server holds. Kiwibro ships no adapters.
- **Kiwibro's own folders, no LM Studio needed**: GGUF models in
  `~/.local/share/kiwibro/models/` and a `llama-server` build in
  `~/.local/share/kiwibro/runtime/` (or one folder below) are found before LM Studio's;
  llama.cpp's own download cache (`~/.cache/llama.cpp`) is scanned too.

### Changed

- **An idle engine holds no model memory**: llama.cpp unloads the model after 30 minutes
  without a request (`--sleep-idle-seconds`; `KIWIBRO_IDLE_SLEEP_S`, 0 = never) and reloads
  it on the next one. The first message after such a pause re-reads the chat.

## [2.5.0] — 2026-10-30

The optimized engine: LM Studio's models on the GPU (the integrated one too), thinking that
never makes the model re-read the chat, memory that stays flat through long sessions, and
background work only when it is worth it. Measured on a Ryzen 5 7530U laptop (Radeon Vega 7
iGPU, 38 GB) with `spark-x2.6-4b` IQ2_M; package power from the APU's own sensor.

### Added

- **Graphics acceleration** for the direct engine, now called the *Optimized engine* (a
  switch in Settings → Models; new setting `direct_gpu`: `auto` | `off`, default `auto`).
  Kiwibro asks each GPU build of llama.cpp LM Studio installed (Vulkan, CUDA, ROCm) which
  GPUs it sees (`--list-devices`, once per build; software renderers ignored) and runs the
  model on one with every layer that fits (`--gpu-layers auto`). LM Studio itself ran this
  laptop's models on the CPU. Vulkan on the iGPU against all six CPU cores:

  | | CPU | iGPU |
  |---|---|---|
  | prompt processing, spark-x2.6-4b | 54 tok/s | 85–107 tok/s |
  | decode, spark-x2.6-4b | 7.4 tok/s | 8.9–11.7 tok/s |
  | energy per generated token | 3.3 J | 2.4–2.9 J |
  | CPU time per generated token | 0.81 s | 0.04 s |
  | prompt processing / decode, qwen3.8-2b | 112 / 13.6 tok/s | 249 / 17.3 tok/s |

  A Kiwibro chat (3.5k-token prompt) answered its first message in 38 s instead of 67 s,
  and every later turn in 5–7 s instead of 10–15 s; five turns on the iGPU used 14
  CPU-seconds, four on the CPU 601. A build that cannot load a model falls back to the
  next one, ending on the CPU. The settings card names the GPU in use.
- **Thinking budgets** (direct engine). llama.cpp ends a thought itself when a request's
  `thinking_budget_tokens` run out, and the model answers or acts in the same request. The
  template now stays in thinking mode on every turn and each decision is a budget: 0 (no
  thinking), 1,000 tokens for rounds that must act, 2,500 for a turn's first round. Before,
  turning thinking off re-rendered spark-x2.6's system block (measured: 466 of 466 tokens
  re-read, against 1 with a budget of 0), and an acting round that overthought was cut off
  and retried, re-reading the whole chat (190 s for a 6k-token chat on the CPU). A short
  sentence in the model's voice closes a cut-off thought (`reasoning_budget_message`): with
  it the model answered at once (112 tokens), without it it kept reasoning in its answer
  until the cap (400). "Auto" thinking may now switch per turn at no cost.
- **Exact cache telemetry**: llama.cpp's per-request `timings` (`cache_n`, `prompt_n`,
  prompt time, decode speed) replace the estimates in the reply footer ("98% cached"), the
  log and the speed book that sizes background timeouts.
- **Several tool calls per reply** with the direct engine (`parallel_tool_calls`): the
  prompt already asks for batched independent calls; llama.cpp allowed one per reply.

### Changed

- **Long sessions stay flat in memory** (direct engine). Sliding-window and hybrid models
  (spark-x2.6, qwen3.8, lfm2) can only rewind to saved checkpoints; llama.cpp kept 32 per
  slot at 54 MB each, so host memory grew ~110 MB a turn up to ~1.7 GB per slot. Now 8
  (`--ctx-checkpoints 8`): with 4, eight turns stayed at 0.4 GB instead of 1.1 GB, and a
  turn after six tool rounds re-read 445 tokens more (~5 s on the iGPU). The RAM prompt
  cache is a sixth of free memory, 1–4 GiB (was a quarter, up to 8).
- **Background calls no longer move the chat out of the KV cache**
  (`--no-cache-idle-slots`). llama.cpp copied idle slots to the RAM prompt cache and cleared
  them on every new request, so each memory or summary call between two turns moved the
  chat's state out and back, and with a small cache lost it (a full 3.5k-token re-read,
  40 s). Now the chat stays resident; when the KV pool is full llama.cpp drops the least
  recently used idle slot, which in testing was the background one.
- **Memory is learned in the background only when something memorable was said.** An
  extraction is a fresh ~3k-token prompt plus up to 400 tokens of output: on the CPU a
  minute or two of every core after nearly every reply. It now runs when the user states
  something about themselves, their work or a standing preference (a first-person sentence
  that is not a question, or "remember", "prefer", "always", "never", "from now on", …), or
  once a full window has gathered; questions and plain requests wait and are read together
  with the next memorable message. Clear facts are still saved before every reply by code.
- **Opening an old chat prefills at most ~3 minutes of it** ahead of time, at the model's
  measured speed (6k–24k tokens), instead of always up to 24k tokens: on the CPU that was up
  to 7 minutes of every core, wasted when the chat was only read.
- Runtime choice: only the newest LM Studio install's engine preference counts (a left-over
  native install preferred a 2.17 engine that cannot load current models), CPU builds come
  before GPU builds when acceleration is off, and four runtimes are tried before giving up.
- Measured and left off: KV-cache quantization (q8_0 decoded 13% slower on the iGPU), MTP
  drafting for qwen3.8 (no gain), fewer CPU threads (slower and more energy per token),
  `--poll 0` (no change).

## [2.4.0] — 2026-10-26

A direct engine: LM Studio's downloaded models run with llama.cpp itself, without the
LM Studio API or app, tuned for the machine — plus a smaller "smarter" fix for small
models doing arithmetic in code.

### Added

- **Direct engine** (`engine.py`, `gguf.py`; Settings → Models → *Engine*). With
  `engine: "direct"` Kiwibro scans the GGUF files LM Studio downloaded (native and
  Flatpak installs, or any folder), picks LM Studio's bundled `llama-server` (or a custom
  build from Settings / `KIWIBRO_LLAMA_SERVER`, or one on PATH) and runs the selected
  model as its own child process on a private localhost port with a random API key.
  Everything above the client is unchanged: model list (with tools, vision, thinking
  switch, size, trained context), JIT loading, readiness load + warm-up, context
  choices, model teamwork. Measured against the LM Studio API on a Ryzen 5 7530U with
  `spark-x2.6-4b` IQ2_M under the same load: model start 3.6 s; prompt processing
  37–43 tok/s vs 27–34 (every physical core instead of LM Studio's 4 threads; 12 SMT
  threads were slower); decode 6.8 vs 4.7 tok/s on a reply that repeats its input
  (n-gram speculative decoding, no draft model; unchanged on free text); and the
  LM Studio app (~720 MB) need not run. Also on: unified KV pool, `--cache-reuse`, a
  RAM prompt cache sized to free memory, flash attention auto.
- Older llama.cpp builds work: flags missing from a runtime's `--help` are left out; a
  runtime that exits while loading is retried without speculative decoding and then
  the next runtime is tried.
- Servers stop with Kiwibro (also across self-update `execv`), when switching back to
  LM Studio, on *Stop* in Settings (`POST /api/engine/stop`), or when a third model
  needs room; a server answering a request is never stopped. `GET /api/engine` reports
  the runtime, folders and running servers.
- Settings `engine`, `direct_runtime`, `direct_models_dir`, `direct_threads`; env
  `KIWIBRO_ENGINE`, `KIWIBRO_LLAMA_SERVER`, `KIWIBRO_MODELS_DIR`. Switching to direct
  unloads the models Kiwibro's warm-up had loaded in LM Studio (models you loaded there
  yourself stay loaded).

### Changed

- **`run_python` prints a final bare expression**, like a REPL. Small models sent
  `1234 * 5678`, got "(no output)" and then guessed the product (seen live: 7853476 for
  7006652).
- The header, model menu and composer hints name the direct engine instead of
  LM Studio when it is selected.

## [2.3.0] — 2026-10-25

Memory that finds what matters and sessions that keep their thread: the right memories
reach a small model's prompt (and the noise stays out), a chat can pick up what another
chat found, retries and interrupted replies no longer double the request, chats are
findable by what was said in them, and a chat can be private. The app also updates itself
when its code changes, and saves what the user states about themselves before every reply.

### Added

- **Self-updating server** (`selfupdate.py`). The server keeps a content fingerprint of
  the code it serves (`code_version` in `/health` and the new cheap `GET /api/version`).
  A watcher notices changes on disk, waits for them to settle (20 s), checks that the
  new code compiles and imports, and re-executes the server in place once no reply or
  memory extraction is running. Broken code is never switched to (`update_blocked`).
  Open windows poll `/api/version` and reload when the page assets changed
  (`ui_version`), keeping an unsent draft; a backend-only update needs no reload. The launcher compares the fingerprint too and replaces a stale idle server
  before opening the window.
- **Kiwibro in system monitors.** The launcher runs the server in its own systemd user
  scope, `app-kiwibro.scope`, through an interpreter link named `kiwibro`, so the process
  is called `kiwibro` and Resources associates it with the Kiwibro app and icon; ending
  it there (or `systemctl --user stop app-kiwibro.scope`) stops all of it. Started by
  hand, the server still renames itself (`prctl`).
- **Restart / Quit** actions on the app icon and `kiwibro [--restart | --quit | --server]`
  on the command line (`install.sh` links it into `~/.local/bin`).
- **Memory saved by code, not left to the model** (`autofacts.py`, `MemoryEngine.capture`).
  Before every reply, high-precision patterns store what the user just stated about
  themselves (name, place, job, OS, editor, reply language, preferences, projects,
  "remember …" / "forget …"), so it is known on the very next turn even when a small
  model never calls `remember` (the UI shows the memory chip). Questions, hypotheticals,
  reported speech, roleplay and code are never read as facts. Single-valued facts
  (name, location, editor…) are rewritten in place by a later statement.
- **Minimal, adaptive prompt** (`guidance.py`). Message 0 shrank from ~4.8k to ~1.6k
  characters (~900 fewer tokens to prefill on every cold start) and stays byte-stable
  for the KV cache. How to research, code, compute, use the desktop, render charts,
  handle memory or attachments is chosen per turn by code from the message and the
  turn plan, and rides in the context note only when it applies; a greeting gets none.
- **Chat search by content.** The sidebar filter also finds chats by what was said in
  them, with a snippet under the title (`GET /api/conversations/search`).
- **Continuity across chats** (`sessions.py`). When a message refers back ("what did we
  decide yesterday?", "last time", "continue where we left off", "dün"), the turn gets
  a short note on the most recent other chats: title, when, a gist and up to three
  exact matching excerpts. No model call; other messages get nothing extra. `recall`
  also searches other chats, labelled with their title.
- **Retry for an unanswered message.** Opening a chat whose last message never got a
  reply offers Retry.
- **Private chats** (schema v5). The composer's Private pill makes the open chat, or the
  next new one, private: nothing from it is saved to memory (no capture, no extraction,
  and `remember` declines with the reason), and other chats never see it in their notes
  or in `recall`. The chat still uses memory and its own history. Its extraction
  watermark moves on, so making it public later does not learn from the private part.
  A fork stays private; the sidebar marks private chats with a shield.
- **Export as Markdown** from the chat menu: the transcript with tool results folded,
  without reasoning. Reading a chat for export does not prefill it (`?warm=0`).

### Changed

- Memory injection is relevance-gated: pinned memories and the profile (name, reply
  language) always, other memories only when they share a key term with the message
  (below); only matched memories count as used.
- **Memory relevance by key terms** (`terms.py`). Function words are dropped, inflections
  are folded and everyday topics are tagged. "where do I live?" finds "User lives in
  Istanbul", "recommend a dinner" finds the favourite food, and "is the build passing"
  no longer pulls in memories through "is" and "the".
- The user's own self-descriptions ("I am …", "My name is …", "Call me …") count as
  profile: up to three ride on every turn, rendered as "User said: …". Memories that
  start in the first person are rendered the same way, never as the assistant's words.
- Extraction sees only the memories it might change: pinned ones, the profile, and
  those sharing a key term with what the user said. Measured on a 35-memory store:
  32 memories → 5 (the one to update among them), 3,568 → 2,002 prompt characters.
- `recall` leaves out messages still in the working window, since the model already
  has them. Tool results stay recallable.
- Forking copies the chat in one transaction (3,000 messages: 0.05 s instead of 0.48 s)
  and keeps the workspace, privacy, the extraction watermark and, when the fork point
  reaches them, the summary and its segments.
- Chats that opened with small talk ("Hi") are titled from the first real request;
  existing ones are re-titled once at startup. Titles drop filler such as "there has
  been", "can search" and a trailing "about".

### Fixed

- The per-turn context note is reserved before compaction decides, so memory and
  guidance can no longer push a small-context prompt past the window.
- A server re-executing itself could not bind its port again: Werkzeug leaves the
  listening socket inheritable. Inherited descriptors are closed before `execv`.
- The page and static assets are always revalidated (`Cache-Control: no-cache`), so an
  update is never hidden behind the browser's heuristic cache.
- Retry stored the same user message twice, so the model saw the request twice. An
  unanswered identical last message is now reused.
- Retry disappeared when LM Studio was not running. It stays, with the "LM Studio isn't
  running" message.
- Full-text queries matched on function words: "the" or "is" made nearly every message a
  hit. Function words are dropped when the query has other words.
- A memory extraction refused at interpreter shutdown is counted as cancelled, not as a
  failed attempt.
- Two user messages in a row (a reply that failed before any text) reached the model as
  two turns: strict chat templates such as Gemma's reject that, and a re-sent duplicate
  was read twice. They now render as one turn, identically on every later turn.

## [2.2.0] — 2026-10-22

Whole requests on small local models: "tell me about X, then search the web for Y, and
finally write a doc at this location" is split, done step by step, checked on disk and
finished, without asking for permission it does not need, searching in circles or
looping on its own words.

### Added

- **Turn plan** (`plan.py`, no model calls). A request is split into ordered steps
  (sequencing words, sentences, list items) and each is classified: answer, web, write,
  run, read or other. The steps and the exact path to use ride in the per-turn note;
  the UI shows them as a checklist that ticks off (SSE `plan`, `done.plan`). When a
  call finishes a step, the tool result says what is next, or that every tool step is
  done (files checked on disk) and which parts of the reply are still missing. At the
  end, code verifies the plan (the file exists where asked and is not empty, searches
  found something, each explained topic is in the reply); what is left becomes one
  transient nudge (at most two), and a turn that still ends short says so in one line.
  A plan that checks out skips the generic self-check round.
- **Places the user names.** "Write it to ~/Desktop/notes/pi.md" or "save it on my
  desktop" (XDG-aware) now works: that call runs confined to the named folder and is
  graded there, so creating the file needs no approval in smart mode. A named file may
  be written or edited; a named folder allows new files only. A model that drops the
  folder (`pi.md`) is routed to the named file. Home itself, credentials, start-up
  files, system folders and Kiwibro's data are never reachable this way.
- **Research pacing.** A search that nearly repeats one from earlier in the turn is
  refused with a pointer to its results; after three rounds of searching the model is
  told to answer, after five (or one round after the plan's tool steps are done)
  searching stops for the turn. Pages an earlier search of the turn already showed
  keep their title and URL but not their snippet (less prefill per round).

### Changed

- **Repetition loops are cut early and the reply continues.** A block of up to three
  lines repeated ("**The fix**" + the same bullet, seen live a dozen times in a
  bulletin) is cut at its third copy instead of after 12 identical lines. The good
  start is kept and continued with anti-repetition sampling (`repeat_penalty`,
  `frequency_penalty`, that request only; the KV-cached prefix still applies) instead
  of regenerating everything; the stored reply is what the user saw. Deliberation
  loops are still cleared and redone.
- **Thinking has a budget when it is time to act.** With a planned tool step open, or
  after tool results, a request may think 4,000 characters; past that it is retried once
  with thinking off and told the exact next step. Live, a 4B model had drafted the same
  file in its thinking for 20 minutes without ever calling `write_file`.
- **Switching models frees memory.** The model Kiwibro loaded for the previous
  selection is unloaded before the new one loads; models you loaded yourself in
  LM Studio are never touched.
- While a planned file is still unwritten, the reply cap rises to 6,144 tokens (within
  the window's free room), so thinking plus the whole file fit in one call.
- A file call outside the workspace that the user did not name is refused at once,
  without an approval card for a call that could not run.
- Greetings and thanks run no tools.

### Fixed

- A write the user explicitly placed on the Desktop asked for approval and then failed
  with "path is outside the workspace" even when approved (live, `spark-x2.6-4b` with
  thinking on: 16 minutes, no file). Now: 6–12 minutes, file written, no prompt.
- A tool call cut off by the reply limit (`finish_reason: length`) was repaired and run,
  saving a truncated file; it is now refused and redone.
- Compaction during a long tool turn could summarise the user's own request away (and
  leave chat templates without a user turn); the request is now always kept, and a
  mid-turn compaction keeps the turn's note (memory, directives, plan).

## [2.1.0] — 2026-10-22

Smooth sessions on small local models: the model is ready before the first message,
permissions stay out of the way, memory edits itself correctly, replies render what
they show, and the model's own window size stops mattering.

### Added

- **Model readiness** (`readiness.py`). Opening Kiwibro, selecting a model, opening a
  chat or changing a prompt-shaping setting loads the model explicitly (32K window,
  4 parallel slots; 16K/8K when LM Studio refuses; a loaded window under 16K is
  enlarged while idle) and prefills the exact leading messages + tools of the next
  request. Measured with `lfm2.5-1.2b`: the first request takes 6 s instead of 47 s;
  through Kiwibro a new chat's first token came after 7.3 s with 97 % prefix reuse. A
  reply that starts mid-warm-up waits for it on the same prefix and cancels it
  otherwise. `GET /api/models/ready`; the header dot pulses amber while it runs;
  `KIWIBRO_WARMUP=0` turns it off.
- **LM Link and remote servers.** Models from linked devices are listed, loaded and
  warmed like local ones. Settings → LM Studio can point at another server and store
  an API token (`Authorization: Bearer`, write-only; `KIWIBRO_LMSTUDIO_TOKEN`).
- **Rich replies.** Highlighted code (escape-first tokenizer, ~15 languages), coloured
  diffs, `csv`/`tsv` blocks as tables, and live previews of `html`/`svg` blocks with
  Preview/Code tabs. HTML runs in an opaque-origin iframe whose CSP blocks all network
  access; refresh tags are stripped, links are inert, and scripts wait for *Run scripts*.
- **Memory the model can edit.** `remember` gains `action: update | forget` (and `old`)
  so "I moved to Ankara" replaces "lives in Istanbul" and "forget that" works. Every
  memory records its origin (`you` / `chat` / `learned`, schema v4) and the chat it came
  from; the Memory sheet labels and links it. A toast says when something new was
  remembered (checked with growing gaps, since extraction can take a minute on CPU).
- **Messages longer than the window** (up to 400,000 characters) are stored in the
  document library; the model reads the start, the end and a handle to page through the
  rest. The chat keeps the full text.

### Changed

- **Permissions: Automatic or Manual.** Automatic (default; `autonomy: smart`, or
  *refuse risky steps* = `autonomous`) lets the risk policy decide every step and hides
  the per-tool list; Manual (`supervised`) shows the Auto/Ask/Deny list, which now
  applies only there. In Automatic mode the approval card's second button is *Allow in
  this chat* (in-memory, per conversation); in Manual it is *Always* as before. The
  system prompt describes the active mode.
- **Memory extraction waits for quiet.** It runs one chat at a time once no reply has
  streamed for 20 s (`KIWIBRO_MEMORY_IDLE_S`) and no warm-up runs; a reply starting
  cancels it mid-request and it is re-queued, so nothing is skipped (LM Studio stops a
  cancelled request at its next 2048-token batch, so quiet time matters more than the
  cancel). The `remember` tool still saves what you state during the turn. Measured: an
  extraction beside the next reply slowed its first token from 2.8 s to 8.4 s, and stored
  "lives in Istanbul" after that reply had saved "moved to Ankara". A learned fact that a
  newer, related memory already changed is no longer added.
- **Context budget counts the tool schemas** (~3.5k tokens for the auto set), so
  compaction starts before the window overflows; a window too small for the auto set
  gets the minimal set instead.
- The system prompt tells the model what the chat renders (tables, csv, html/svg).

### Fixed

- Small models stored facts about the assistant ("Kiwibro is a local AI agent…") and
  facts nobody stated: `remember` and extraction now refuse both, and saves must be
  grounded in what the user said.
- Extraction "updates" of an unrelated memory overwrote it (measured live with
  `lfm2.5-1.2b`); such an update is now an add, and updates must be grounded too.
  `remember(action="update")` with the old and new fact swapped is put right.
- Memories the user added are never deleted by extraction or evicted at the cap.
- **Stop works during prefill.** LM Studio sends nothing until the first token (75 s for a
  6k-token prompt on this CPU), so the stop flag was only seen then; a watcher now shuts
  the socket down (Kiwibro returns at once; LM Studio drops the request at its next
  2048-token batch).

## [2.0.0] — 2026-10-22

The agent release: complex tool use, model teamwork, risk-graded autonomy with a
command sandbox, and a context/memory efficiency overhaul for long sessions on small
local models.

### Added

- **27 new built-in tools (35 built-in, 45 with extension tools).** Parallel web research (`multi_search`, `fetch_pages`,
  `web_research` with numbered evidence, `browse_page`, multi-tab `browser`);
  codebase management (`grep_files`, `glob_files`, `read_files`, `file_outline`,
  atomic `apply_patch` with diff, `file_manage`, read-only `git`,
  `multi_command` pipelines, persistent `terminal_session`); sandboxed
  `run_python`/`run_javascript` snippets; computer use (`system_info`, `open_path`,
  `clipboard`, `notify`, `screenshot`); persistent `task_board`; `recall` over
  memory + episodic history. Optional extension tools plug into the same catalog.
- **Capability-aware model teamwork.** `model_info` lists every local LM Studio
  model with capabilities; `delegate`/`describe_image` hand bounded side-questions
  to the smallest adequate installed model (e.g. vision) and return to the main
  model; `study_file` answers questions about long files by chunk→notes→merge.
  When no model fits, the playbook falls back to solving it with sandboxed code.
- **Tool profiles & parallel execution.** `auto` offers one fixed 20-tool set sized for
  1–4B models (the rest of the catalog runs when called by name); explicit profiles
  (full/minimal/coding/research/desktop) remain. Independent read/search calls in one
  round run concurrently.
- **Local inference engine.** Prompts keep a byte-stable prefix so LM Studio reuses its
  KV cache (measured 124 s → 1.3 s for a 4k-token prompt on a laptop CPU; a new chat's
  first token in 2.4 s instead of 17.3 s); a `reasoning` setting (auto/on/off) with a
  "Think" control in the composer, decided once per turn; utility calls never think;
  per-reply speed line (time to first token, tokens/s, cached share); LM Studio v1
  metadata (reasoning options, size, loaded window); helper models loaded/unloaded via
  `/api/v1/models/load|unload` with a free-RAM guard and shared leases; images downscaled
  before vision calls; one-click larger context window from the context ring.
- **Attachments.** Attach, paste or drop images, audio, video and documents. Images and
  video keyframes are described by the main model if it can see, otherwise by the
  smallest installed vision model (loaded and unloaded for it); audio, SVG — and images
  when no vision model exists — get facts measured by code. Files live in the workspace,
  so every tool can work on them.
- **Markdown:** tables with alignment, task lists, nested lists, h5/h6.
- **Mid-turn steering.** `POST /api/chat/steer` (send while a reply runs) applies
  user corrections at the next step; `done` now reports turn `stats`.
- **Risk-graded autonomy.** Every tool call is graded safe → critical by a bash-aware
  command analyser (quotes, heredocs, substitutions, pipelines, wrappers, scripts it
  runs, decodable payloads; hardened against ~150 red-team bypasses) and decided
  auto/ask/deny by the new `autonomy` setting: *smart* (default) runs safe and undoable
  work and asks before risky steps, *supervised* follows the permission list,
  *autonomous* never waits and refuses risky steps with reasons the model can act on.
  Critical actions (wiping home, `sudo`, start-up-file writes, credential
  exfiltration) are always refused. Graded per-turn breakers escalate mass deletes and
  edits; after 3 failed tool calls in a row the model is coached to change approach and
  after 6 its tools pause for the turn (measured live: a 16-round path-guessing loop on a
  4B model dropped to 6 rounds); a duplicate-call loop guard and all-or-nothing patches remain.
- **Command sandbox.** `run_command`, terminal sessions and `run_python`/`run_javascript`
  run in bubblewrap inside a systemd scope: read-only root, writable workspace (snippets:
  scratch only, no network), private `/tmp`, own PID namespace, credentials and session
  bus hidden, memory/task caps, whole process group killed on timeout. Commands use a
  Kiwibro-owned HOME (`~/.cache/kiwibro/home`) so caches never land in your projects, while
  git keeps your identity. Feature-detected and self-tested; `sandbox` setting auto /
  strict (no network) / off.
- **Staying on task.** A directive ledger built from your messages (no extra model calls)
  carries the goal, constraints, standing choices and overridden instructions into each
  turn; after real work the model gets one transient checklist to verify its result.
- **Folders and servers.** `workspace` binds a conversation to a folder you name
  (schema v3); `remote` runs commands and copies files over SSH with your own keys and
  `~/.ssh/config` hosts (unknown hosts need approval; server commands graded).
- **Tool calls that work on 1–4B models.** Malformed JSON, misspelled tool and argument
  names, wrong types and out-of-range values are repaired against each tool's schema;
  calls written as text in ten common formats (Hermes, Qwen, Llama, Mistral, harmony,
  DeepSeek, Gemma `tool_code`, ReAct, JSON, `name(...)`) are recovered, with their markup
  hidden while streaming; errors show the exact valid usage. Models without native tool
  calling get a text tool protocol. A silent reply after tool results gets one nudge.
- **Content guard.** Secrets in tool output become `[SECRET_n]` placeholders (filled in
  for local files and commands, refused in web requests, never stored in chat history);
  prompt-injection text in pages, documents and files is fenced and makes risky tools
  ask for approval for a few turns; overwrites that would replace code with
  `... rest unchanged` placeholders or clobber binary files are blocked, and big
  shrinks or folder deletes are escalated.
- **Checkpoints and `undo_changes`.** Every agent file change (write, edit, patch,
  move, copy, delete) is snapshotted outside the workspace and can be undone step by step.
- **Document library.** `doc_search`, `doc_read`, `doc_add` and `doc_list` over an
  on-disk FTS5 index of PDF, Word, ODT, EPUB, PowerPoint, Excel, HTML, Markdown, text,
  code, CSV and JSON; workspace documents index automatically. Over-long tool output is
  paged into the library (head and tail inline, the rest readable by handle) instead of
  being truncated. `convert_document` converts between Markdown, HTML, Word, ODT, EPUB, RST,
  LaTeX, text, PDF and Office formats with the installed pandoc / WeasyPrint / LibreOffice /
  pdftotext (never overwriting; undoable). `study_file` now reads PDF/Office documents and
  studies the parts of long documents that answer the question.
- **Offline compute.** `calculate` (exact math, unit conversion, date arithmetic) is
  offered on every turn; `analyze_table` profiles, filters and aggregates CSV/JSON files
  by streaming them.

### Changed

- Tool rounds per reply are configurable (`max_tool_rounds`, default 16).
- Replies that collapse into filler or repetition loops (seen live on a 2-bit 4B model: ~6
  minutes of '...' per turn) or circle in deliberation without acting ("so the content is
  kiwi\n? No…" for 7,600 characters) are cut off as they stream, cleaned from the screen and retried
  once with a corrective nudge on the same cached prompt; a second collapse ends the round
  with an honest note.
- Model-written JSON everywhere (memory extraction, titles, utility calls) is repaired by the
  same parser as tool calls: a trailing comma from a 4B model used to drop the extracted
  memory silently (live: "User prefers short, direct answers" now saved).
- Memory extraction timeouts follow measured model speed (a fixed 8 s never finished on a
  CPU-only laptop, so memories were silently never saved); one extraction per chat at a time.
- One permission table: extension tools carry their own defaults
  (`config.permission_defaults()`); Settings validates enum settings from one table.
- Model entries expose `vision` + `capabilities`; vision shown in model lists.
- Tool results are head+tail shaped before storage; fetched pages are cached (5 min).

### Changed — context and efficiency

- **Major context and efficiency overhaul of the hot path.** Token estimation is
  C-speed and now self-calibrates per model from LM Studio's reported
  `prompt_tokens`. Old tool results decay with age (newest outputs stay detailed;
  older ones shrink to a head+tail excerpt) instead of being re-sent in full on
  every turn — a 360-message tool-heavy conversation now sends ~56% fewer prompt
  tokens. Compaction summarises only the oldest slice needed to get back under
  budget (more recent history stays verbatim), and the summariser now sees the
  whole segment rather than only its newest part. Agent tool rounds append only
  new messages instead of rebuilding the full history from SQLite each round.
- **Faster plumbing.** SQLite connections are reused per thread, memory counting
  uses `COUNT(*)`, settings reads are served from a write-versioned cache, model
  list fetches are single-flight, and streamed token deltas are coalesced into
  fewer SSE frames. Context preparation on the benchmark conversation dropped
  from ~13 ms to ~3 ms.

### Fixed — web search and memory

- **Web search returns relevant results, fast.** Brave (429), Bing HTML (empty) and
  DuckDuckGo (bot wall) were all failing, so every query fell through to Wikipedia
  and returned off-topic pages. A Yahoo provider now leads; providers run in
  parallel tiers that stop once they have enough hits; results must contain enough
  of the query's content words (stricter for Wikipedia/Bing RSS), and an empty
  result tells the model how to rephrase instead of handing it junk. Keep-alive
  sessions, lxml parsing and parallel snippet enrichment cut latency: 10 live
  queries were 10/10 relevant at ~1 s each.
- **Memory saving is reliable.** New memories no longer evict themselves at the cap;
  merges keep their kind; a non-JSON or timed-out extraction no longer stalls the
  watermark; reasoning blocks and truncated JSON are never parsed as facts;
  extracted facts must be grounded in the conversation (small models copied prompt
  examples); pinned memories are safe from extraction; recall matches
  singular/plural; the agent prompt says when to call `remember`.

## [1.1.0] — 2026-10-21

Identity and polish update.

### Changed

- **Models now know they are Kiwibro.** The system prompt explicitly names the agent,
  its local LM Studio setup, the current model id, the workspace, the tools available
  this turn (and their permission model), memory/summary context, and the current
  local time. Utility prompts (titles, summaries, memory extraction) are branded too.
- **Status markers are no longer green dots.** Loaded/idle/warning states use a small
  geometric diamond marker (header model pill, sidebar footer, model popover, settings
  status card and model list). The memory metadata separator is a thin dash.
- **Desktop launcher self-updates.** `/health` now reports `started_at`; launching
  Kiwibro restarts a running server when repository sources changed since it started,
  so the app always serves current code after an update.

### Fixed

- Fake-LM e2e harness matches prompt text case-insensitively after the prompt rewrite.

## [1.0.0] — 2026-10-21

First release: a local-first AI agent for Linux with a native-feel browser GUI.

### Added

- **Local chat with LM Studio** — streaming replies, reasoning shown collapsed,
  markdown and copyable code blocks, stop/abort, automatic model listing with
  loaded state, context size and tool capability. Switch models from the header
  without touching transcripts or memory.
- **Context engine that never breaks** — token estimation, dynamic per-model
  budgets, rolling conversation summaries injected into the prompt, tool-output
  trimming and hard fallbacks. Context-limit errors from LM Studio are recovered
  automatically instead of surfacing.
- **Memory without chaos** — async extraction of durable facts after replies,
  normalisation + fuzzy dedupe, six categories (fact, preference, project, person,
  decision, plus pinned), FTS search, editable/deletable from the memory sheet.
  Memory is global, model-independent and capped.
- **Agent tools with permissions** — `web_search`, `fetch_page`, `read_file`,
  `list_files`, `write_file`, `replace_in_file`, `run_command`, `remember`.
  Read-only tools run automatically; writes and commands ask with an inline
  approval card (Allow / Always / Deny, 120 s timeout). `Always` persists.
- **Safety rails** — workspace sandbox with symlink-safe path containment,
  SSRF-guarded page fetching, command blocklist, timeouts and output caps,
  loopback-only server with DNS-rebinding host guard, 4 MiB request cap.
- **Native Ubuntu feel** — dark GNOME-style window, hand-drawn kiwi mark, app
  icons and a `.desktop` launcher that opens a Chrome app window. Browser GUI
  only: no Electron and no external assets.
- **Fully local** — SQLite (WAL + FTS5) in `~/.local/share/kiwibro`, workspace in
  `~/Kiwibro`, loopback server, no telemetry, no CDN/fonts.
- **Quality gate** — 67 pytest unit/API tests and 54 deterministic fake-LM
  end-to-end checks (streaming, approvals, compaction, recovery, security),
  plus a Playwright browser rig and a GitHub Actions CI workflow.

### Notes

- Browsers with ES modules and `ReadableStream` are required (current Chrome,
  Chromium, Firefox, Edge).
- LM Studio must run its local server (default `http://127.0.0.1:1234`).
- Memory extraction runs asynchronously after a reply; the UI refreshes counts
  shortly after `done`, when the memory sheet opens and on window focus.
