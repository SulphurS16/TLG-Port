//! What the launcher knows and does, and its pages: tabs, the page's controls, a line that says what there is to say, and the buttons every page has. The settings come from the one table (`tlg_config::table`)
//! that the game's own pages and the player's files come from too. Everything the launcher changes is in the files the game reads itself; what the game changes while it runs is read again.
//!
//! (Laid out as another launcher, `crates/launcher/src/app.rs` there, which all their ports take over since 2026-12-28; before that it was their another launcher's. How the shaders are prepared and
//! DLSS is fetched is that one's too.)

use crate::shortcuts::{self, Place};
use crate::ui::{BAD, DIM, TEXT, Ui, id};
use crate::update::{self, Offer};
use crate::work::{self, For, Told, Work};
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime};
use tlg_config::bindings::{Bindings, CONTROLS, Input, LAYOUT, PADS, input_label, key_name, pad_label};
use tlg_config::paths::{GAME, Layout, Paths, program};
use tlg_config::saves::SaveInfo;
use tlg_config::screens::Screen;
use tlg_config::settings::Language;
use tlg_config::table::{self, DEFS, Def, Here, Kind, LANGUAGE, OWN, OWN_RATES, Page};
use tlg_config::{Values, carry, exit, game, saves, time, trophy, values, words};

/// Where the launcher leads, and what the line above says of it while the pointer or the keys are on it.
const LINKS: [(&str, &str, &str); 2] = [("Join the Discord", "https://discord.gg/rSr5JhxxtZ", ""), (RESHELVE, "https://github.com/SulphurS16/Reshelve-Launcher", "One launcher for all of SulphurS16's ports.")];
/// The one launcher for all ports, called so in every language. Its button is there from the day it is out (`App::reshelve`).
const RESHELVE: &str = "Reshelve Launcher";

const TABS: [&str; 10] = ["Game", "Display", "Graphics", "Effects", "Audio", "Interface", "Controls", "Key Bindings", "Saves", "Extras"];
/// Keys the game itself has a use for: its settings' page and the whole screen.
const TAKEN: [Input; 2] = [Input::Key(0x79), Input::Key(0x7A)];

/// Where a page's controls begin, and how wide they can be.
const LEFT: f32 = 16.0;
const WIDE: f32 = 748.0;
/// The lists beside their names.
const LIST: (f32, f32) = (220.0, 340.0);
const FIRST: f32 = 62.0;
/// From row to row, and where a page has more of them than fit so.
const STEPS: [f32; 2] = [40.0, 34.0];
const MANY: usize = 11;

/// The setting beside which a number of the player's own can be written.
const LIMIT: &str = "frame_cap";
/// As long as Play waits for the word whether the graphics card is prepared. (It is there in a second or so. A driver that doesn't answer keeps nobody from playing.)
const A_MOMENT: Duration = Duration::from_secs(6);
/// So often the preparing is begun again where it ends before it is through. (What was made by then is kept, and a program the driver crashed over is left out the next time.)
const TRIES: u32 = 8;

/// What the window has to do for the launcher.
#[derive(Debug, PartialEq)]
pub enum Act {
    Close,
    Hide,
    Show,
    Open(String),
    Pick(For, Option<PathBuf>),
}

/// What is known of the graphics card: whether all is made that the game needs of it.
#[derive(Clone, Copy, PartialEq)]
enum Card {
    Unknown,
    /// The game's program looks at it now. (Nothing is made by that.)
    LookedAt,
    Bare,
    Prepared,
    /// It can't be prepared any further: what is missing is made while the game runs.
    AsFarAsItGoes,
}

/// A question over the page.
struct Ask {
    text: String,
    buttons: Vec<&'static str>,
    tick: Option<(&'static str, bool)>,
    then: Then,
}
#[derive(Clone, Copy, PartialEq)]
enum Then {
    Reset,
    Remove,
    Nothing,
    Close,
    Logs,
    Dlss,
    Overlays,
    Move,
    PlayAnyway,
}

enum Release {
    None,
    Offered(Offer),
    Fetching(String, f32),
    Installing,
}

/// The control whose new key or button is waited for.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Catching {
    /// The first or the second input of one of `CONTROLS`.
    Key(usize, usize),
    /// A controller's, for one of `PADS`.
    Pad(usize),
    /// The key that lets go of the mouse.
    Free,
}
/// What the player gave it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Got {
    Input(Input),
    /// Its place in `PAD_NAMES`.
    Pad(u8),
}

pub struct App {
    paths: Paths,
    /// The launcher's own program, and the game's beside it.
    own: PathBuf,
    program: PathBuf,
    values: Values,
    bindings: Bindings,
    /// The controller used last is a PlayStation one: its buttons are called so.
    pub sony: bool,
    /// When the player's two files were last written.
    stamps: [Option<SystemTime>; 2],
    unread: bool,
    /// The settings the player has set since the launcher started: a first start's own picks leave them.
    mine: BTreeSet<String>,
    here: Here,
    /// The PC's language and country.
    pc: Option<(String, String)>,
    tab: usize,
    /// Another page is shown: nothing stays open of the last one.
    pub turned: bool,
    game: Option<(PathBuf, Option<PathBuf>)>,
    /// No game was set before: the first one that is whole says which languages there are.
    newcomer: bool,
    wrong: Vec<String>,
    /// The update is missing, or lies somewhere it isn't found by itself: its folder has a place of its own then.
    apart: bool,
    /// Another version's folder that holds the game's.
    elsewhere: Option<PathBuf>,
    trophy_key: bool,
    /// The save that was taken over last, as the player chose it.
    imported: String,
    /// The game's program looks at this PC.
    measuring: bool,
    /// Whether the shaders are prepared for the graphics card; how far that is while it goes on.
    card: Card,
    preparing: Option<f32>,
    /// How often that ended before it was through.
    tries: u32,
    /// When Play was pressed before it was known whether the shaders are prepared.
    pressed: Option<Instant>,
    running: bool,
    safe: bool,
    custom_rate: bool,
    status: (String, bool),
    ask: Option<Ask>,
    backups: Vec<SaveInfo>,
    release: Release,
    /// The Reshelve Launcher is out: GitHub said so now or at an earlier start.
    reshelve: bool,
    /// How far NVIDIA's file for DLSS is, while it is fetched.
    dlss: Option<f32>,
    catching: Option<Catching>,
    /// What its texts are in (None: English), and whether that is a test's word.
    language: Option<&'static str>,
    told_so: bool,
    /// For tests: what stood above the buttons in the last picture.
    pub above: String,
    pub work: Work,
    pub acts: Vec<Act>,
}

impl App {
    /// `language`: what its texts are to be in, for tests; `pc`: the PC's own.
    pub fn new(paths: Paths, own: PathBuf, language: Option<&'static str>, pc: Option<(String, String)>, work: Work) -> App {
        let game = program(&paths.exe_dir, GAME);
        let mut a = App {
            paths, own, program: game, values: Values::default(), bindings: Bindings::default(), sony: false, stamps: [None; 2], unread: false, mine: BTreeSet::new(), here: Here::default(), pc, tab: 0, turned: false, game: None,
            newcomer: true, wrong: Vec::new(), apart: false, elsewhere: None, trophy_key: false, imported: String::new(), measuring: false, card: Card::Unknown, preparing: None, tries: 0, pressed: None, running: false, safe: false, custom_rate: false,
            status: Default::default(), ask: None, backups: Vec::new(), release: Release::None, reshelve: false, dlss: None, catching: None, language, told_so: language.is_some(), above: String::new(), work, acts: Vec::new(),
        };
        a.speak();
        a.take_over();
        a.reshelve = a.paths.reshelve().is_file();
        a.here.screens = tlg_config::screens::list();
        a.read_again();
        a.newcomer = a.values.get("game_dir").is_empty();
        a.this_pc();
        a.look_at_game();
        if let Some(pid) = work::running(&a.paths.last_run()) {
            a.running = true;
            a.say("The game is running.");
            a.work.watch(pid);
        } else if files::read(&a.paths.last_run()).ok().flatten().is_some_and(|t| t.starts_with("running") || t.starts_with("fault")) {
            a.say("The game didn't close properly last time. Safe Mode may help.");
        }
        if a.values.on("check_updates") && update::possible(&a.paths.exe_dir) {
            a.work.release();
            if !a.reshelve {
                a.work.reshelve();
            }
        }
        a.look_at_card();
        a
    }

    /// A new version's empty profile takes over an earlier one's; what only that one needed goes.
    fn take_over(&mut self) {
        if carry::is_empty(&self.paths) && let Some(e) = carry::find_earlier(&self.paths) {
            match carry::carry_over(&self.paths, &e) {
                Ok((p, what)) => {
                    self.paths = p;
                    if !what.is_empty() {
                        self.say(&format!("Settings and saves were carried over from {}.", e.dir.file_name().unwrap_or(e.dir.as_os_str()).to_string_lossy()));
                    }
                }
                Err(err) => self.fail(&format!("Some settings or saves weren't carried over. {err}")),
            }
        }
        if self.package() {
            update::tidy(&self.paths.exe_dir);
            let (own, list) = (self.own.clone(), self.paths.shortcuts());
            let _ = std::thread::spawn(move || shortcuts::follow(&own, &list)).join();
        }
        crate::dlss::keep(&self.paths);
    }

    /// The language of the launcher's texts: the game's, which the player chooses on the first page; the PC's own where that isn't among the game's and nothing else was chosen.
    fn speak(&mut self) {
        if self.told_so {
            return;
        }
        let (set, pc) = (Language::of(&self.values.get(LANGUAGE)), self.pc.as_ref());
        let pcs = pc.and_then(|(l, c)| Language::of_pc(l, c)).unwrap_or(Language::English);
        let own = pc.and_then(|(l, c)| words::of_pc(l, c));
        let has = |l: Language| self.here.languages.iter().any(|h| h.0 == l.key());
        let l = if set == pcs || set == Language::English && !has(pcs) {
            own
        } else {
            let there = |code: &str| self.game.as_ref().is_some_and(|(g, _)| g.join(format!("trico_{code}.psarc")).exists());
            Some(set.variant(there).unwrap_or(set.variants()[0]).1)
        };
        self.language = l.filter(|l| words::say(l, "Play").is_some() && crate::words::writes(l));
    }
    pub fn language(&self) -> Option<&'static str> {
        self.language
    }

    /// A text in the player's language.
    pub fn t(&self, text: &str) -> String {
        self.language.and_then(|l| words::say(l, text)).unwrap_or_else(|| text.to_string())
    }
    fn say(&mut self, t: &str) {
        self.status = (t.to_string(), false);
    }
    fn fail(&mut self, t: &str) {
        self.status = (t.to_string(), true);
    }

    // ---- What is on the disk -----------------------------------------------------------------------------------------------------------------------------

    /// The screens as they are now.
    pub fn screens(&mut self, l: Vec<Screen>) {
        self.here.screens = l;
    }
    fn this_pc(&mut self) {
        let f = self.paths.this_pc();
        let when = |p: &Path| std::fs::metadata(p).and_then(|m| m.modified()).ok();
        if let Ok(Some(t)) = files::read(&f) {
            let (screens, languages) = (std::mem::take(&mut self.here.screens), std::mem::take(&mut self.here.languages));
            self.here = Here { screens, languages, ..Here::read(&t) };
            self.about_dlss();
            self.first_picks();
        }
        // (Asked for where it isn't known, or another version of the game would say more.)
        if self.program.is_file() && when(&f) < when(&self.program) && !self.running && !self.measuring {
            self.measuring = true;
            self.work.this_pc(&self.program);
        }
    }
    /// What is in DLSS's way on a card that can do it, by what lies there now: what the game found may be older than how the last start went, or an earlier version's word.
    fn about_dlss(&mut self) {
        if self.here.does_dlss() {
            let (there, failed) = (crate::dlss::is_there(&self.paths), self.paths.dlss_trials().failed());
            (self.here.dlss, self.here.dlss_file, self.here.dlss_failed) = (there && !failed, !there, there && failed);
        }
    }
    /// A first start's settings are still to be chosen for this PC.
    fn chooses(&self) -> bool {
        !self.unread && (!self.values.there || self.values.get("auto_settings") == "pending")
    }
    /// The game's files are right, and nobody else needs the graphics card: is it prepared? (Only the game's program can say so, going by the card, its driver and itself. It makes nothing for that.)
    fn look_at_card(&mut self) {
        if self.card == Card::Unknown && self.preparing.is_none() && self.can_prepare() {
            self.card = Card::LookedAt;
            self.work.is_prepared(&self.program);
        }
    }
    fn can_prepare(&self) -> bool {
        self.wrong.is_empty() && !self.measuring && !self.running && self.program.is_file() && !matches!(self.release, Release::Installing)
    }
    /// Its driver makes all the game needs. Only the player has that begun, by a button, never the launcher by itself (the owner, 2026-12-28).
    fn prepare(&mut self) {
        if self.preparing.is_none() && self.can_prepare() {
            (self.preparing, self.tries) = (Some(0.0), 0);
            self.say("");
            self.work.prepare(&self.program);
        }
    }
    /// Ends that; what is made by then is kept.
    fn leave_it(&mut self) {
        (self.preparing, self.pressed) = (None, None);
        // (What it was at when it was ended by us isn't what ended it.)
        if self.work.leave_it() {
            self.paths.dlss_trials().stopped();
        }
    }
    /// The settings and saves as their files have them.
    pub fn read_again(&mut self) {
        let files = [self.paths.settings_file(), self.paths.input_file()];
        let stamps = files.each_ref().map(|f| std::fs::metadata(f).and_then(|m| m.modified()).ok());
        if stamps != self.stamps || stamps == [None; 2] {
            match Values::read(&self.paths) {
                Ok((v, _)) => {
                    (self.values, self.unread, self.stamps) = (v, false, stamps);
                    self.bindings = Bindings::load(&files[1]).0;
                    self.first_picks();
                    self.speak();
                }
                Err(_) => {
                    self.unread = true;
                    self.fail("The settings can't be read.");
                }
            }
        }
        self.trophy_key = trophy::read_key(&self.paths.user).is_some();
        self.backups = saves::backups(&self.paths.save_backups());
        self.about_dlss();
    }
    /// Before the game's first start: what it would pick for this PC is shown already, and written with the first change. What the player has set stays.
    fn first_picks(&mut self) {
        if self.unread || self.values.there && self.values.get("auto_settings") != "pending" {
            return;
        }
        for (k, v) in self.here.first.clone() {
            // (Another value than at first is the player's, set before anything was known of the PC.)
            if !self.mine.contains(&k) && table::def(&k).is_some_and(|d| self.values.get(&k) == d.default) {
                let _ = self.values.put(&k, &v);
            }
        }
        // (While nothing is known of the PC, the game's own first start does it.)
        if !self.here.first.is_empty() {
            let _ = self.values.put("auto_settings", "done");
        }
    }
    fn look_at_game(&mut self) {
        self.game = game::find(&self.paths, &self.values);
        self.wrong = match &self.game {
            Some((g, u)) => game::problems(g, u.as_deref()),
            None => vec!["Choose the folder that holds the game and its update.".into()],
        };
        self.apart = self.game.as_ref().is_some_and(|(g, u)| !game::is_merged(g) && (u.is_none() || game::meant(g).is_none_or(|m| m.1 != *u)));
        let dirs: Vec<PathBuf> = self.game.iter().flat_map(|(g, u)| [Some(g.clone()), u.clone()]).flatten().collect();
        self.here.languages = self.game.as_ref().map(|(g, _)| game::languages(g)).unwrap_or_default();
        self.elsewhere = (self.paths.layout != Layout::Dev).then(|| dirs.iter().find_map(|d| carry::other_version(d, &self.paths.exe_dir))).flatten();
        // The game in the player's own language, where its files hold it.
        let l = self.pc.as_ref().and_then(|(l, c)| Language::of_pc(l, c)).map(|l| l.key());
        let l = l.filter(|l| self.newcomer && !self.mine.contains("language") && self.here.languages.iter().any(|h| h.0 == *l));
        if let (true, Some((g, u))) = (self.wrong.is_empty() && self.newcomer, self.game.clone()) {
            self.newcomer = false;
            l.into_iter().for_each(|l| drop(self.values.put(LANGUAGE, l)));
            // (Found by itself: the settings name it from now on, for the game to find it there too.)
            self.take_folders(&g, u.as_deref());
        }
        self.speak();
        // (Another copy of the game may lack something the last one had.)
        if self.preparing.is_none() {
            self.card = Card::Unknown;
            self.look_at_card();
        }
    }
    fn take_folders(&mut self, game: &Path, update: Option<&Path>) {
        let text = |p: &Path| p.to_string_lossy().into_owned();
        let _ = self.values.put("game_dir", &text(game)).and_then(|()| self.values.put("update_dir", &update.map_or(String::new(), text)));
        self.write();
    }
    /// Sets a setting and writes the file.
    fn set(&mut self, key: &str, value: &str) {
        if self.unread {
            return self.fail("The settings can't be read.");
        }
        if self.values.put(key, value).is_err() {
            return;
        }
        self.mine.insert(key.to_string());
        self.write();
        if key == LAYOUT {
            self.bindings.lay_out(value);
        }
        if key == LANGUAGE {
            self.speak();
            // (What stood at the bottom was said in the last one.)
            self.status = Default::default();
        }
    }
    /// A value was chosen from its list.
    pub fn choose(&mut self, key: &str, to: &str) {
        match to {
            // (NVIDIA's file for it isn't here: it is offered right away, and DLSS is chosen once it is.)
            "dlss" if self.here.dlss_file => self.pressed("dlss"),
            // (It couldn't start: the next start tries it as if nothing had been.)
            "dlss" if self.here.dlss_failed => {
                self.paths.dlss_trials().again();
                self.about_dlss();
                self.set(key, to);
            }
            _ => self.set(key, to),
        }
    }
    fn write(&mut self) {
        match self.values.write(&self.paths) {
            Ok(()) => self.written(),
            Err(e) => self.fail(&format!("The settings can't be saved. {e}")),
        }
    }
    fn write_bindings(&mut self) {
        match self.bindings.save(&self.paths.input_file()) {
            Ok(()) => {
                self.values.know_layout(self.bindings.layout());
                self.written();
            }
            Err(e) => self.fail(&format!("The settings can't be saved. {e}")),
        }
    }
    /// It went well: what went wrong before isn't news any more.
    fn written(&mut self) {
        if self.status.1 {
            self.say("");
        }
        self.stamps = [self.paths.settings_file(), self.paths.input_file()].map(|f| std::fs::metadata(f).and_then(|m| m.modified()).ok());
    }
    /// A build in its project: nothing of it is replaced or removed.
    fn package(&self) -> bool {
        self.paths.exe_dir.join(update::LIST).is_file()
    }
    /// The saves' folder.
    fn saves(&self) -> PathBuf {
        match self.values.get("save_folder").as_str() {
            "default" => self.paths.saves(),
            f => PathBuf::from(f),
        }
    }

    // ---- What comes from outside -------------------------------------------------------------------------------------------------------------------------

    pub fn told(&mut self, t: Told) {
        // (Each of these opened the graphics card as the game does.)
        let opened = matches!(t, Told::ThisPc(_) | Told::There(_) | Told::Ready | Told::Prepared(_));
        self.take(t);
        if opened {
            self.about_dlss();
        }
    }
    fn take(&mut self, t: Told) {
        match t {
            Told::Picked(_, None) => {}
            Told::Picked(For::Game, Some(p)) => {
                // (Whichever of the two was picked, or the folder they lie in.)
                let (g, u) = game::meant(&p).unwrap_or((p, None));
                self.take_folders(&g, u.as_deref());
                self.look_at_game();
            }
            Told::Picked(For::Update, Some(p)) => {
                let g = self.game.as_ref().map_or_else(PathBuf::new, |g| g.0.clone());
                let u = game::meant(&p).and_then(|m| m.1).unwrap_or(p);
                self.take_folders(&g, Some(&u));
                self.look_at_game();
            }
            Told::Picked(For::Saves, Some(p)) => self.move_saves(&p.to_string_lossy()),
            Told::Picked(For::Import, Some(p)) => {
                let title = self.game.as_ref().map(|g| game::title(&g.0)).filter(|t| saves::is_title(t)).unwrap_or_else(|| saves::TITLE.to_string());
                match saves::import(&p, &self.saves(), &self.paths.save_backups(), &title) {
                    Ok(()) => {
                        self.imported = p.display().to_string();
                        self.say("The save is imported.");
                    }
                    Err(e) => self.fail(&e),
                }
                self.read_again();
            }
            Told::ThisPc(known) => {
                self.measuring = false;
                let chooses = self.chooses();
                if known {
                    self.this_pc();
                }
                if let Some(card) = self.here.cards.first().filter(|_| chooses && !self.here.first.is_empty() && self.status.0.is_empty()).cloned() {
                    self.say(&format!("Settings chosen for your {card}."));
                }
                self.look_at_card();
            }
            // (On a slow PC it may come after Play has given up waiting for it and asked. With everything there the question has its answer.)
            Told::There(Ok(true)) if self.card == Card::Bare && self.preparing.is_none() => {
                self.card = Card::Prepared;
                if self.ask.as_ref().is_some_and(|a| a.then == Then::PlayAnyway) {
                    self.ask = None;
                    self.start();
                }
            }
            // (Something else has come meanwhile.)
            Told::There(_) if self.card != Card::LookedAt => {}
            // (A card that can't do it is better known now than at Play.)
            Told::There(Err(exit::START)) => {
                (self.card, self.pressed) = (Card::AsFarAsItGoes, None);
                self.fail(exit::said(exit::START).unwrap_or(""));
            }
            Told::There(r) => self.card_is(if r == Ok(true) { Card::Prepared } else { Card::Bare }),
            // (Whole it is only once that is said.)
            Told::Preparing(f) => self.preparing = self.preparing.map(|_| f.min(0.99)),
            Told::Ready if self.preparing.is_some() => self.is_prepared(Card::Prepared),
            Told::Ready => {}
            Told::Prepared(code) => {
                if self.preparing.is_none() || self.running {
                } else if code == exit::START {
                    (self.card, self.preparing, self.pressed) = (Card::AsFarAsItGoes, None, None);
                    self.fail(exit::said(code).unwrap_or(""));
                } else if ![exit::FINE, exit::ARGUMENT, exit::FILES, exit::ADDRESSES, exit::PROCESSOR].contains(&code) && self.tries < TRIES {
                    // (It crashed, or the driver did under it: on from where it was.)
                    self.tries += 1;
                    self.work.prepare(&self.program);
                } else {
                    // (However it went, nothing keeps the player from playing: what is missing is made then.)
                    self.is_prepared(Card::AsFarAsItGoes);
                }
            }
            Told::Ended(code) => self.ended(code),
            Told::Release(Ok(Some(o))) => {
                if !matches!(self.release, Release::Fetching(..) | Release::Installing) {
                    self.release = Release::Offered(o);
                }
            }
            Told::Release(_) => {}
            Told::Reshelve => {
                self.reshelve = true;
                // (It isn't asked again. Where that can't be written the next start asks once more.)
                let f = self.paths.reshelve();
                let _ = f.parent().map(std::fs::create_dir_all);
                let _ = std::fs::write(f, "The Reshelve Launcher is out.\n");
            }
            Told::Far(f) => {
                if let Release::Fetching(_, far) = &mut self.release {
                    *far = f;
                }
            }
            Told::Fetched(o, Ok(names)) if !self.running => {
                self.release = Release::Installing;
                self.work.install(&self.paths.exe_dir, names, &o);
            }
            Told::Fetched(o, r) => {
                self.release = Release::Offered(o);
                self.fail(&r.err().unwrap_or_else(|| "Close the game first.".into()));
            }
            Told::DlssFar(f) => self.dlss = Some(f),
            Told::Dlss(r) => {
                self.dlss = None;
                match r {
                    // (Whoever fetched it had chosen it.)
                    Ok(()) => {
                        self.paths.dlss_trials().again();
                        self.about_dlss();
                        crate::dlss::noted(&self.paths);
                        self.set("upscaler", "dlss");
                        self.say("DLSS is ready.");
                    }
                    Err(e) => self.fail(&e),
                }
            }
            Told::Installed(Ok(())) => self.acts.push(Act::Close),
            Told::Installed(Err(e)) => {
                self.release = Release::None;
                self.fail(&e);
                self.acts.push(Act::Show);
            }
        }
    }

    fn ended(&mut self, code: u32) {
        (self.running, self.safe) = (false, false);
        self.acts.push(Act::Show);
        // (Whatever it was at when somebody ended it isn't what ended it.)
        if exit::outside(code) {
            self.paths.dlss_trials().stopped();
        }
        self.stamps = [None; 2];
        self.read_again();
        self.this_pc();
        self.status = Default::default();
        // (A driver may be new since.)
        self.card = Card::Unknown;
        self.look_at_card();
        let Some(said) = exit::said(code) else {
            update::played(&self.paths.exe_dir);
            // (Another upscaler worked in its place, which nobody was told.)
            if self.here.dlss_failed && self.values.get("upscaler") == "dlss" {
                self.say(table::DLSS_FAILED);
            }
            return;
        };
        self.look_at_game();
        if code == exit::FILES {
            self.tab = 0;
            self.turned = true;
            return self.fail(said);
        }
        // (The game's own words where it left some.)
        let own = files::read(&self.paths.last_run()).ok().flatten().and_then(|t| t.split_once('\n').map(|(_, w)| w.trim().to_string())).filter(|w| !w.is_empty());
        let text = own.unwrap_or_else(|| said.to_string());
        // Another program's overlay was in the way: the game can do without them.
        let blamed = self.newest_run().and_then(|d| files::read(&d.join("crash.txt")).ok().flatten()).is_some_and(|t| t.contains("another program's overlay"));
        self.ask = Some(if code >= exit::FAULT && blamed && self.values.on("overlays") {
            Ask { text: format!("{said}\n\nAnother program was drawing over it. Start the game without such overlays from now on?"), buttons: vec!["Turn Off Overlays", "Close"], tick: None, then: Then::Overlays }
        } else if code >= exit::FAULT {
            Ask { text, buttons: vec!["Open Logs", "Close"], tick: None, then: Then::Logs }
        } else {
            Ask { text, buttons: vec!["OK"], tick: None, then: Then::Nothing }
        });
    }

    /// Play was pressed.
    pub fn play(&mut self) {
        if !self.can_play() {
            return;
        }
        match self.card {
            Card::Prepared | Card::AsFarAsItGoes => self.start(),
            Card::Bare => {
                self.pressed = None;
                self.ask = Some(Ask { text: "The shaders aren't prepared yet. The game may stutter without them.".into(), buttons: vec!["Prepare Shaders", "Play Anyway", "Cancel"], tick: None, then: Then::PlayAnyway });
            }
            // (Right after the launcher opened. As soon as it is known the game starts, or the player is asked.)
            _ if self.pressed.get_or_insert_with(Instant::now).elapsed() <= A_MOMENT => self.look_at_card(),
            _ => self.card_is(Card::Bare),
        }
    }
    /// The game was started past the launcher, and isn't prepared: that is as good as Play.
    pub fn play_soon(&mut self) {
        self.pressed = Some(Instant::now());
    }
    /// It is known now whether the graphics card is prepared: whoever pressed Play before that has their answer.
    fn card_is(&mut self, c: Card) {
        self.card = c;
        if self.pressed.is_some() {
            self.play();
        }
    }
    /// All that play needs is there. That is only said, and answers the question whether to play without it: the game starts when the player presses Play, never by itself (the owner, 2026-12-28).
    fn is_prepared(&mut self, c: Card) {
        (self.card, self.preparing) = (c, None);
        if self.ask.as_ref().is_some_and(|a| a.then == Then::PlayAnyway) {
            self.ask = None;
        }
        // (The first page has a line of its own for it.)
        if c == Card::Prepared && self.tab != 0 {
            self.say("The shaders are ready.");
        }
    }
    /// Something moves by itself: another picture is wanted soon.
    pub fn busy(&self) -> bool {
        self.pressed.is_some()
    }
    fn start(&mut self) {
        self.leave_it();
        // (What a first start picks is written before it, so that it doesn't pick again.)
        if self.values.unwritten() {
            self.write();
        }
        match self.work.play(&self.paths.last_run(), &self.program, self.safe) {
            Ok(()) => {
                self.running = true;
                self.say("The game is running.");
                self.acts.push(Act::Hide);
            }
            Err(e) => self.fail(&format!("The game can't be started. {e}")),
        }
    }
    fn can_play(&self) -> bool {
        !self.running && self.wrong.is_empty() && self.program.is_file() && !matches!(self.release, Release::Installing)
    }
    pub fn closing(&self) -> bool {
        // (Not while files are being replaced.)
        !matches!(self.release, Release::Installing)
    }
    /// This launcher is the new one after an update.
    pub fn updated(&mut self) {
        let changes = update::came_up(&self.paths.exe_dir);
        let text = format!("{}\n\n{changes}", self.t(&format!("Version {} is installed.", env!("CARGO_PKG_VERSION"))));
        self.ask = Some(Ask { text: text.trim().to_string(), buttons: vec!["OK"], tick: None, then: Then::Nothing });
    }
    pub fn recovered(&mut self) {
        self.say("The update was interrupted. The old version is back.");
    }

    // ---- A new key or button -----------------------------------------------------------------------------------------------------------------------------

    /// The kind of input waited for now: keys and the mouse (false), or a controller's (true).
    pub fn catching(&self) -> Option<bool> {
        self.catching.map(|c| matches!(c, Catching::Pad(_)))
    }
    /// The control waited for, and what it has now.
    fn waited(&self, c: Catching) -> (&'static str, String) {
        let named = |l: Vec<String>| if l.is_empty() { "-".to_string() } else { l.join(", ") };
        match c {
            Catching::Key(i, _) => (CONTROLS[i].label, named(self.bindings.inputs(CONTROLS[i].control).iter().map(|k| self.t(&input_label(*k))).collect())),
            Catching::Pad(i) => (label_of(PADS[i].0), named(self.bindings.pad(PADS[i].0).iter().map(|k| self.t(pad_label(*k, self.sony))).collect())),
            Catching::Free => ("Free the Mouse", self.t(&input_label(Input::Key(self.bindings.release_key)))),
        }
    }
    /// The input the player gave (None: left as it was).
    pub fn caught(&mut self, got: Option<Got>) {
        let Some(c) = self.catching.take() else { return };
        self.status = Default::default();
        let (name, now) = self.waited(c);
        let name = self.t(name);
        let cant = |a: &mut App, i: String| a.fail(&format!("{i} can't be used. {name} stays {now}."));
        match (c, got) {
            (_, None) => {}
            (Catching::Key(..) | Catching::Free, Some(Got::Input(i))) if TAKEN.contains(&i) => cant(self, input_label(i)),
            (Catching::Key(n, slot), Some(Got::Input(i))) => {
                let control = CONTROLS[n].control;
                let lost = self.bindings.bound_to(i).into_iter().find(|o| *o != control).and_then(|o| CONTROLS.iter().find(|c| c.control == o));
                self.bindings.unbind_elsewhere(i, control);
                self.bindings.set_slot(control, slot, Some(i));
                self.write_bindings();
                let new = self.t(&input_label(i));
                match lost {
                    Some(o) => self.say(&format!("{name} is now {new}. {} has it no longer.", self.t(o.label))),
                    None => self.say(&format!("{name} is now {new}.")),
                }
            }
            (Catching::Free, Some(Got::Input(Input::Key(k)))) => {
                self.set("release_mouse", &key_name(k));
                self.bindings.release_key = k;
            }
            (Catching::Free, Some(Got::Input(i))) => cant(self, input_label(i)),
            (Catching::Pad(n), Some(Got::Pad(i))) => {
                self.bindings.set_pad(PADS[n].0, Some(i));
                self.write_bindings();
                let new = self.t(pad_label(i, self.sony));
                self.say(&format!("{name} is now {new}."));
            }
            _ => {}
        }
    }

    // ---- The pages ---------------------------------------------------------------------------------------------------------------------------------------

    /// Draws the window's picture and does what the player did in it. Whether another picture has to follow at once.
    pub fn draw(&mut self, mut ui: Ui) -> bool {
        // (Pressed before it was known whether the graphics card is prepared.)
        if self.pressed.is_some() {
            if self.can_play() { self.play() } else { self.pressed = None }
        }
        ui.deaf = self.ask.is_some() || self.catching.is_some();
        let names: Vec<String> = TABS.iter().map(|n| self.t(n)).collect();
        if let Some(n) = ui.tabs((12.0, 10.0, 756.0, 30.0), &names, self.tab) {
            (self.tab, self.custom_rate, self.turned) = (n, false, true);
            if !self.running {
                self.status = Default::default();
            }
        }
        match TABS[self.tab] {
            "Game" => self.game_page(&mut ui),
            "Key Bindings" => self.bindings_page(&mut ui),
            "Saves" => self.saves_page(&mut ui),
            t => self.settings_page(&mut ui, table::PAGES.iter().find(|p| p.1 == t).map_or(Page::None, |p| p.0)),
        }
        self.bottom(&mut ui);
        if self.ask.is_some() {
            ui.deaf = false;
            self.question(&mut ui);
        }
        ui.end()
    }

    /// What there is to say, or what the control under the pointer is for.
    fn line(&self, hint: &Option<String>) -> (String, letters::paper::Colour) {
        let percent = |f: f32| (f * 100.0) as u32;
        match (self.catching, hint, &self.release) {
            (Some(c), ..) => {
                let (name, now) = self.waited(c);
                let name = self.t(name);
                (if self.catching() == Some(true) { format!("Press the new button for {name}. Esc keeps {now}.") } else { format!("Press the new key for {name}. Esc keeps {now}.") }, TEXT)
            }
            (None, Some(h), _) => (h.clone(), DIM),
            (None, None, Release::Fetching(v, f)) => (format!("Downloading version {v}, {} %", percent(*f)), TEXT),
            (None, None, Release::Installing) => ("Installing...".to_string(), TEXT),
            (None, None, _) if self.dlss.is_some() => (format!("Downloading DLSS, {} %", percent(self.dlss.unwrap())), TEXT),
            // (The first page has a row for that.)
            (None, None, _) if !self.status.1 && self.preparing.is_some() && self.tab != 0 => (format!("Preparing shaders, {} %", percent(self.preparing.unwrap())), TEXT),
            (None, None, Release::Offered(o)) if self.status.0.is_empty() => (format!("Version {} is out.", o.version), TEXT),
            (None, None, _) if self.measuring && self.chooses() => ("Choosing settings for this PC...".to_string(), TEXT),
            _ => (self.status.0.clone(), if self.status.1 { BAD } else { TEXT }),
        }
    }
    /// The buttons every page has, and that line above them. (The buttons come first: one of them has something to say there too.)
    fn bottom(&mut self, ui: &mut Ui) {
        let busy = matches!(self.release, Release::Fetching(..) | Release::Installing);
        let mut l: Vec<(&str, String, f32, bool)> = vec![("play", self.t("Play"), 120.0, self.can_play()), ("reset", self.t("Reset Settings..."), 130.0, !self.running), ("logs", self.t("Open Logs"), 100.0, true)];
        if self.package() {
            l.push(("remove", self.t("Uninstall..."), 110.0, !self.running && !busy));
        }
        match &self.release {
            Release::Offered(_) => l.push(("update", self.t("Update"), 88.0, !self.running)),
            Release::None if update::earlier(&self.paths.exe_dir).is_some() => l.push(("back", self.t("Undo Update"), 100.0, !self.running)),
            _ => {}
        }
        // (At the row's right end.)
        let links = l.len();
        l.extend(LINKS.iter().filter(|k| k.0 != RESHELVE || self.reshelve).map(|(n, ..)| (*n, self.t(n), 150.0, true)));
        let row = in_a_row(&l.iter().map(|(_, n, w, _)| (n.as_str(), *w)).collect::<Vec<_>>(), |t, main| if main { ui.width_main(t) } else { ui.width(t) });
        let (mut x, mut pressed) = (LEFT, None);
        for (i, ((k, _, _, works), (n, w))) in l.iter().zip(&row).enumerate() {
            if i == links {
                x = x.max(LEFT + WIDE - row[links..].iter().map(|b| b.1).sum::<f32>() - 8.0 * (l.len() - links - 1) as f32);
            }
            let what = LINKS.iter().find(|to| to.0 == *k).map_or(String::new(), |to| self.t(to.2));
            if ui.button_for(id(k), (x, 548.0, *w, 36.0), n, i == 0, *works, &what) {
                pressed = Some(*k);
            }
            x += w + 8.0;
        }
        let (said, colour) = self.line(&ui.hint);
        let said = self.t(&said);
        // (One line; two where a language needs them.)
        if ui.width(&said) <= WIDE { ui.label((LEFT, 518.0, WIDE, 20.0), &said, colour) } else { _ = ui.paragraph(LEFT, 511.0, WIDE, &said, colour) }
        self.above = said;
        if let Some(k) = pressed {
            self.pressed(k);
        }
    }

    fn pressed(&mut self, k: &str) {
        match k {
            "play" => self.play(),
            "prepare" if self.preparing.is_some() => {
                self.leave_it();
                self.say("");
            }
            "prepare" => self.prepare(),
            "reset" => self.ask = Some(Ask { text: "Put all settings back to default?".into(), buttons: vec!["Reset", "Cancel"], tick: None, then: Then::Reset }),
            "logs" => self.logs(),
            "dlss" if self.dlss.is_some() => {}
            "dlss" => self.ask = Some(Ask { text: "DLSS needs a file from NVIDIA. Download it now? By doing so you accept NVIDIA's license.".into(), buttons: vec!["Download", "License", "Cancel"], tick: None, then: Then::Dlss }),
            "remove" => self.ask = Some(Ask { text: "Remove the port from this PC? The game's files stay.".into(), buttons: vec!["Uninstall", "Cancel"], tick: Some(("Delete saves too", false)), then: Then::Remove }),
            "update" => {
                if let Release::Offered(o) = std::mem::replace(&mut self.release, Release::None) {
                    self.release = Release::Fetching(o.version.clone(), 0.0);
                    self.say("");
                    self.work.fetch(&self.paths.exe_dir, &o);
                }
            }
            "back" => match update::go_back(&self.paths.exe_dir) {
                Ok(()) => self.acts.push(Act::Close),
                Err(e) => self.fail(&e),
            },
            _ => {
                if let Some((_, to, _)) = LINKS.iter().find(|l| l.0 == k) {
                    self.acts.push(Act::Open(to.to_string()));
                }
            }
        }
    }
    fn newest_run(&self) -> Option<PathBuf> {
        std::fs::read_dir(self.paths.logs()).into_iter().flatten().flatten().map(|e| e.path()).filter(|p| p.is_dir()).max()
    }
    /// The newest run's folder.
    fn logs(&mut self) {
        match self.newest_run() {
            Some(p) => self.acts.push(Act::Open(p.to_string_lossy().into_owned())),
            None => self.say("There are no logs yet."),
        }
    }

    fn question(&mut self, ui: &mut Ui) {
        let (w, h) = ui.size();
        let a = self.ask.as_ref().unwrap();
        let text = a.text.split("\n\n").map(|p| self.t(p)).collect::<Vec<_>>().join("\n\n");
        let wide = (ui.width(text.lines().max_by_key(|l| l.len()).unwrap_or("")) + 60.0).clamp(300.0, 480.0);
        // (Measured first, by writing it outside of the picture.)
        let high = ui.paragraph(0.0, -4000.0, wide - 40.0, &text, TEXT) + 4000.0 + if a.tick.is_some() { 30.0 } else { 0.0 } + 44.0 + 46.0;
        let (x, y) = (((w - wide) / 2.0).round(), ((h - high) / 2.0).max(8.0).round());
        ui.sheet((x, y, wide, high), 46.0);
        let at = ui.paragraph(x + 20.0, y + 22.0, wide - 40.0, &text, TEXT) + 8.0;
        // (Enter does what was asked for, but for what can't be undone. Each question has places of its own: the keys begin anew in it.)
        let own = |n: usize| id(&format!("{} {n}", a.text));
        let (first, tick) = (if a.then == Then::Remove { a.buttons.len() - 1 } else { 0 }, own(9));
        let mut ids: Vec<_> = (0..a.buttons.len()).map(own).collect();
        ids.swap(0, first);
        ids.push(tick);
        ui.keys_on(&ids);
        let mut turned = None;
        if let Some((t, on)) = a.tick {
            turned = ui.check(tick, (x + 20.0, at, wide - 40.0, 20.0), &self.t(t), on, "");
        }
        let mut right = x + wide - 14.0;
        let mut chosen = None;
        for (i, b) in a.buttons.iter().enumerate().rev() {
            let t = self.t(b);
            let bw = (ui.width(&t) + 28.0).max(88.0);
            if ui.button(own(i), (right - bw, y + high - 36.0, bw, 26.0), &t, false, true) {
                chosen = Some(i);
            }
            right -= bw + 6.0;
        }
        if ui.input.key == Some(crate::ui::Key::Back) {
            chosen = Some(a.buttons.len() - 1);
        }
        if let (Some(on), Some(a)) = (turned, self.ask.as_mut()) {
            a.tick.as_mut().unwrap().1 = on;
        }
        if let Some(i) = chosen {
            let a = self.ask.take().unwrap();
            self.answered(&a, i);
        }
    }
    fn answered(&mut self, a: &Ask, i: usize) {
        match (a.then, i) {
            (Then::Close, _) => self.acts.push(Act::Close),
            (Then::Logs, 0) => self.logs(),
            (Then::Overlays, 0) => self.set("overlays", "off"),
            (Then::Dlss, 0) => {
                self.dlss = Some(0.0);
                self.say("");
                // (Among the player's things: every later version finds it there.)
                self.work.dlss(self.paths.upscalers());
            }
            (Then::Dlss, 1) => {
                self.acts.push(Act::Open(crate::dlss::LICENCE.to_string()));
                self.pressed("dlss");
            }
            // (Or they go on being prepared.)
            (Then::PlayAnyway, 0) => self.prepare(),
            (Then::PlayAnyway, 1) => self.start(),
            (Then::Reset, 0) => self.reset(),
            (Then::Move, 0) => self.move_here(),
            (Then::Remove, 0) => {
                let saves = a.tick.is_some_and(|t| t.1);
                let text = match crate::remove::remove(&self.paths, saves) {
                    Ok(()) => "The port is removed.".to_string(),
                    Err(e) => format!("The port is removed. Delete the rest by hand. {e}"),
                };
                self.ask = Some(Ask { text, buttons: vec!["OK"], tick: None, then: Then::Close });
            }
            _ => {}
        }
    }
    fn reset(&mut self) {
        if let Err(e) = values::keep(&self.paths) {
            return self.fail(&format!("The settings can't be saved. {e}"));
        }
        // (As a first start picks them for this PC.)
        for d in DEFS.iter().filter(|d| !table::KEPT.contains(&d.key) && d.key != table::PRESET) {
            match self.here.at_first(d) {
                v if v == d.default => self.values.clear(d.key),
                v => {
                    let _ = self.values.put(d.key, &v.to_string());
                }
            }
        }
        self.write();
        self.bindings.reset();
        self.bindings.mouse(&self.values);
        if !self.status.1 {
            self.write_bindings();
        }
        if !self.status.1 {
            self.say("All settings are back to default.");
        }
    }
    /// The game's folders come out of another version's folder into this one's.
    fn move_here(&mut self) {
        let Some((mut g, mut u)) = self.game.clone() else { return };
        for d in [Some(g.clone()), u.clone()].into_iter().flatten().filter(|d| carry::other_version(d, &self.paths.exe_dir).is_some()).collect::<Vec<_>>() {
            match carry::move_into(&d, &self.paths.exe_dir) {
                // (The update's folder may lie in the game's.)
                Ok(to) => [Some(&mut g), u.as_mut()].into_iter().flatten().for_each(|p| if let Ok(rest) = p.strip_prefix(&d) { *p = if rest.as_os_str().is_empty() { to.clone() } else { to.join(rest) } }),
                Err(e) => {
                    self.fail(&format!("The folder can't be moved. {e}"));
                    break;
                }
            }
        }
        self.take_folders(&g, u.as_deref());
        self.look_at_game();
    }
    /// Another folder for the saves: one that has none yet gets those there are.
    fn move_saves(&mut self, to: &str) {
        let from = self.saves();
        self.set("save_folder", to);
        let now = self.saves();
        if let Err(e) = saves::take_along(&from, &now) {
            self.set("save_folder", &if from == self.paths.saves() { "default".to_string() } else { from.to_string_lossy().into_owned() });
            self.fail(&format!("The saves can't be copied there. {e}"));
        }
    }

    // ---- What the pages are made of -------------------------------------------------------------------------------------------------------------------------

    /// A setting: a tick, or its name and what it is set to. What does nothing as things are is grey, and says why.
    fn row(&mut self, ui: &mut Ui, y: f32, d: &'static Def) {
        let key = d.key;
        let now = self.values.get(key);
        let help = table::help(d, &self.here, |t| self.t(t));
        let name = self.t(d.label);
        let v = table::values(key, &self.here, &self.values);
        ui.off = table::idle(key, &self.here, &self.values).map(|why| self.t(why));
        // (One that can't be here has nothing to tick: it is shown, and says why.)
        if d.kind == Kind::Toggle && (v.len() == 2 || ui.off.is_some()) {
            if let Some(on) = ui.check(id(key), (LEFT, y + 1.0, 540.0, 22.0), &name, now == "on", &help) {
                self.set(key, if on { "on" } else { "off" });
            }
            ui.off = None;
            return;
        }
        ui.label((LEFT, y, LIST.0 - LEFT - 8.0, 23.0), &name, TEXT);
        if v.is_empty() {
            if let Some(t) = ui.edit(id(key), (LIST.0, y, LIST.1, 24.0), &now, 200, &help) {
                self.set(key, t.trim());
            }
            ui.off = None;
            return;
        }
        let i = table::index(&v, &now);
        let names: Vec<String> = v.iter().map(|(_, n)| self.t(n)).collect();
        // (DLSS that is chosen and can't be had as it is: chosen again it is offered, or tried, once more.)
        ui.again = key == "upscaler" && now == "dlss" && (self.here.dlss_file || self.here.dlss_failed);
        let picked = ui.combo(id(key), (LIST.0, y, LIST.1, 26.0), &names, i, &help);
        ui.again = false;
        if let Some(i) = picked {
            let to = v[i].0.clone();
            if to == OWN {
                self.custom_rate = true;
            } else {
                self.custom_rate &= key != LIMIT;
                self.choose(key, &to);
            }
        }
        ui.off = None;
        if key == LIMIT && self.custom_rate {
            let help = self.t(&format!("Enter a number from {} to {}.", OWN_RATES.0, OWN_RATES.1));
            let shown = if now.parse::<u32>().is_ok() { now } else { String::new() };
            if let Some(t) = ui.edit(id("own rate"), (LIST.0 + LIST.1 + 8.0, y, 60.0, 24.0), &shown, 4, &help) {
                self.custom_rate = false;
                if t.trim().parse::<i32>().is_ok_and(|n| (OWN_RATES.0..=OWN_RATES.1).contains(&n)) {
                    self.set(key, t.trim());
                } else {
                    self.fail(&format!("Enter a number from {} to {}.", OWN_RATES.0, OWN_RATES.1));
                }
            }
        }
    }
    /// A folder: its name, its place, and what can be done with it. Which button was pressed.
    fn folder(&mut self, ui: &mut Ui, y: f32, label: &str, from: f32, shown: &str, buttons: &[&'static str]) -> Option<&'static str> {
        let name = self.t(label);
        ui.label((LEFT, y, from - LEFT, 24.0), &name, TEXT);
        let mut right = LEFT + WIDE;
        let mut pressed = None;
        for b in buttons.iter().rev() {
            let t = self.t(b);
            let w = (ui.width(&t) + 20.0).max(96.0);
            if ui.button(id(&format!("{label} {b}")), (right - w, y - 1.0, w, 26.0), &t, false, true) {
                pressed = Some(*b);
            }
            right -= w + 8.0;
        }
        ui.shown((from, y, right - from, 24.0), shown);
        pressed
    }
    /// Where the places of these folders begin, beside their names.
    fn beside(&self, ui: &Ui, labels: &[&str]) -> f32 {
        LEFT + labels.iter().map(|l| ui.width(&self.t(l)) + 12.0).fold(100.0, f32::max)
    }
    fn switch(&mut self, ui: &mut Ui, y: f32, label: &str, on: bool, help: &str) -> Option<bool> {
        ui.check(id(label), (LEFT, y, WIDE, 22.0), &self.t(label), on, &self.t(help))
    }
    /// Buttons in a row under a table: name, and whether it does anything now. Which was pressed.
    fn buttons(&mut self, ui: &mut Ui, x: f32, y: f32, l: &[(&'static str, String, bool)]) -> Option<&'static str> {
        // (Closer around their words where a language's are too long for the row.)
        let around = |a: f32, least: f32| l.iter().map(|b| (ui.width(&b.1) + a).max(least)).collect::<Vec<_>>();
        let mut wide = around(28.0, 100.0);
        if wide.iter().sum::<f32>() + 8.0 * (l.len() - 1) as f32 > LEFT + WIDE - x {
            wide = around(12.0, 0.0);
        }
        let (mut x, mut pressed) = (x, None);
        for ((k, n, works), w) in l.iter().zip(wide) {
            if ui.button(id(k), (x, y, w, 28.0), n, false, *works) {
                pressed = Some(*k);
            }
            x += w + 8.0;
        }
        pressed
    }

    fn settings_page(&mut self, ui: &mut Ui, page: Page) {
        let l: Vec<&'static Def> = table::on(page, table::shows_later()).filter(|d| d.key != LANGUAGE && table::is_offered(d.key, &self.here, &self.values)).collect();
        let step = STEPS[(l.len() > MANY) as usize];
        for (i, d) in l.into_iter().enumerate() {
            self.row(ui, FIRST + i as f32 * step, d);
        }
    }

    fn game_page(&mut self, ui: &mut Ui) {
        let text = |p: &Path| p.display().to_string();
        let (game, update) = self.game.as_ref().map_or_else(Default::default, |(g, u)| (text(g), u.as_deref().map_or(String::new(), text)));
        let from = self.beside(ui, if self.apart { &["Game Folder", "Update Folder"] } else { &["Game Folder"] });
        match self.folder(ui, 64.0, "Game Folder", from, &game, if game.is_empty() { &["Choose..."] } else { &["Choose...", "Open"] }) {
            Some("Open") => self.acts.push(Act::Open(game)),
            Some(_) => self.acts.push(Act::Pick(For::Game, self.game.as_ref().map(|g| g.0.clone()))),
            None => {}
        }
        // (Its own place only where it is needed: most lies with the game, and is found there.)
        if self.apart {
            match self.folder(ui, 98.0, "Update Folder", from, &update, if update.is_empty() { &["Choose..."] } else { &["Clear", "Choose...", "Open"] }) {
                Some("Open") => self.acts.push(Act::Open(update)),
                Some("Clear") => {
                    let g = self.game.clone().unwrap().0;
                    self.take_folders(&g, None);
                    self.look_at_game();
                }
                Some(_) => self.acts.push(Act::Pick(For::Update, self.game.as_ref().and_then(|g| g.1.clone().or_else(|| g.0.parent().map(Path::to_path_buf))))),
                None => {}
            }
        }
        let mut y = if self.apart { 136.0 } else { 102.0 };
        if self.wrong.is_empty() {
            let t = self.t(&format!("Game found, version {}", game::UPDATE_VERSION.trim_start_matches('0')));
            y = ui.paragraph(LEFT, y, WIDE, &t, TEXT);
            if let Some(title) = self.game.as_ref().map(|g| game::title(&g.0)).filter(|t| !game::tried(t)) {
                let t = self.t(&format!("{title} is untested but should work."));
                y = ui.paragraph(LEFT, y + 2.0, WIDE, &t, TEXT);
            }
        }
        // (A folder that lacks nearly everything: the first of it says enough.)
        const SAID: usize = 5;
        for l in self.wrong.iter().take(SAID).cloned().collect::<Vec<_>>() {
            let l = self.t(&l);
            y = ui.paragraph(LEFT, y, WIDE, &l, BAD) + 2.0;
        }
        if self.wrong.len() > SAID {
            let l = self.t(&format!("And {} more.", self.wrong.len() - SAID));
            y = ui.paragraph(LEFT, y, WIDE, &l, BAD) + 2.0;
        }
        if self.here.no_card.is_some() {
            let l = self.t(exit::said(exit::START).unwrap_or(""));
            y = ui.paragraph(LEFT, y, WIDE, &l, BAD) + 2.0;
        }
        if let Some(d) = &self.elsewhere {
            let l = self.t(&format!("The game lies in the folder of another version, {}. Deleting that deletes the game too.", d.file_name().unwrap_or(d.as_os_str()).to_string_lossy()));
            y = ui.paragraph(LEFT, y + 6.0, WIDE, &l, TEXT) + 6.0;
            let b = self.t("Move Here") + "...";
            if self.buttons(ui, LEFT, y, &[("move", b, !self.running)]).is_some() {
                self.ask = Some(Ask { text: "Move the game into this version's folder?".into(), buttons: vec!["Move", "Cancel"], tick: None, then: Then::Move });
            }
            y += 30.0;
        }
        y = (y + 10.0).max(136.0);
        self.row(ui, y, table::def(LANGUAGE).expect("in the table"));
        y = self.about_shaders(ui, y + STEPS[0]);
        self.trophy_row(ui, y + 8.0);
        y += 48.0;
        if let Some(on) = self.switch(ui, y, "Safe Mode", self.safe, "Starts once in a window with default settings.") {
            self.safe = on;
        }
        y += 30.0;
        for k in ["overlays", "check_updates"] {
            if k == "overlays" || update::possible(&self.paths.exe_dir) {
                self.row(ui, y - 1.0, table::def(k).unwrap());
                y += 30.0;
            }
        }
        if shortcuts::offered() {
            for (p, label) in [(Place::Desktop, "Desktop Shortcut"), (Place::Menu, if cfg!(windows) { "Start Menu Shortcut" } else { "App Menu Shortcut" })] {
                if let Some(on) = self.switch(ui, y, label, shortcuts::has(p), "") {
                    let (own, list) = (self.own.clone(), self.paths.shortcuts());
                    // (The system's own objects make them: on a thread of their own.)
                    if let Ok(Err(e)) = std::thread::spawn(move || shortcuts::set(p, on, &own, &list)).join() {
                        self.fail(&format!("The shortcut can't be changed. {e}"));
                    }
                }
                y += 30.0;
            }
        }
    }
    /// Whether the shaders are prepared, and the button that has it done, or stopped. How far down that goes.
    fn about_shaders(&mut self, ui: &mut Ui, y: f32) -> f32 {
        if !self.wrong.is_empty() || !self.program.is_file() {
            return y;
        }
        ui.label((LEFT, y, LIST.0 - LEFT - 8.0, 23.0), &self.t("Shaders"), TEXT);
        let text = match (self.preparing, self.card) {
            (Some(f), _) => format!("Preparing shaders, {} %", (f * 100.0) as u32),
            (_, Card::Bare) => "Not prepared yet, takes a few minutes".into(),
            (_, Card::Prepared) => "Ready".into(),
            (_, Card::AsFarAsItGoes) => "Ready, except for some shaders".into(),
            _ => String::new(),
        };
        let button = match (self.preparing, self.card) {
            (Some(_), _) => Some("Stop"),
            (_, Card::Bare) => Some("Prepare Shaders"),
            _ => None,
        };
        let mut wide = 0.0;
        if let Some(b) = button.map(|b| self.t(b)) {
            wide = (ui.width(&b) + 20.0).max(96.0);
            if ui.button(id("prepare"), (LEFT + WIDE - wide, y - 1.0, wide, 26.0), &b, false, self.preparing.is_some() || self.can_prepare()) {
                self.pressed("prepare");
            }
        }
        ui.label((LIST.0, y, WIDE + LEFT - LIST.0 - wide - 12.0, 23.0), &self.t(&text), TEXT);
        y + 26.0
    }

    /// The player's own PS4 trophy key, which opens the names of the game's trophies: written or pasted in, checked, and never shown again.
    fn trophy_row(&mut self, ui: &mut Ui, y: f32) {
        ui.label((LEFT, y, LIST.0 - LEFT - 8.0, 24.0), &self.t("PS4 Trophy Key (optional)"), TEXT);
        if self.trophy_key {
            ui.shown((LIST.0, y, LIST.1, 24.0), &self.t("Saved"));
            let t = self.t("Clear");
            let w = (ui.width(&t) + 20.0).max(96.0);
            if ui.button(id("clear key"), (LIST.0 + LIST.1 + 8.0, y - 1.0, w, 26.0), &t, false, true) {
                match std::fs::remove_file(trophy::key_path(&self.paths.user)) {
                    Ok(()) => self.trophy_key = false,
                    Err(e) => self.fail(&format!("The trophy key can't be written. {e}")),
                }
            }
            return;
        }
        let help = self.t("Your PS4 trophy key, 32 digits. With it the game names its trophies.");
        let Some(t) = ui.edit(id("trophy key"), (LIST.0, y, LIST.1, 24.0), "", 200, &help) else { return };
        let Some(key) = trophy::parse_key(&t) else { return self.fail("That is no trophy key. One has 32 digits from 0 to F.") };
        let dirs: Vec<&Path> = self.game.iter().flat_map(|(g, u)| [u.as_deref(), Some(g.as_path())]).flatten().collect();
        match if dirs.is_empty() { Ok(()) } else { trophy::check_key(&dirs, &key).map(drop) } {
            Err(e) => self.fail(&e),
            Ok(()) => match trophy::write_key(&self.paths.user, &key) {
                Ok(()) => {
                    self.trophy_key = true;
                    self.say("The trophy key is saved.");
                }
                Err(e) => self.fail(&format!("The trophy key can't be written. {e}")),
            },
        }
    }

    fn saves_page(&mut self, ui: &mut Ui) {
        let (own, folder) = (self.values.get("save_folder") != "default", self.saves());
        let from = self.beside(ui, &["Save Folder", "Import PS4 Save"]);
        match self.folder(ui, 64.0, "Save Folder", from, &folder.display().to_string(), if own { &["Default", "Choose...", "Open"] } else { &["Choose...", "Open"] }) {
            Some("Open") => {
                let _ = std::fs::create_dir_all(&folder);
                self.acts.push(Act::Open(folder.to_string_lossy().into_owned()));
            }
            Some("Default") => self.move_saves("default"),
            Some(_) => self.acts.push(Act::Pick(For::Saves, Some(folder.clone()))),
            None => {}
        }
        let imported = self.imported.clone();
        if self.folder(ui, 100.0, "Import PS4 Save", from, &imported, &["Choose..."]).is_some() {
            if self.running { self.fail("Close the game first.") } else { self.acts.push(Act::Pick(For::Import, None)) }
        }
        self.row(ui, 138.0, table::def("save_backups").unwrap());
        let rows: Vec<Vec<String>> = self
            .backups
            .iter()
            .map(|b| {
                let (stamp, replaced) = saves::when(&b.dir);
                let at = time::said(&stamp);
                vec![self.t(&if replaced { format!("Replaced {at}") } else { format!("Backup of {at}") }), b.stage.as_deref().map_or(String::new(), saves::place)]
            })
            .collect();
        let head = self.t(if rows.is_empty() { "No Backup" } else { "Backups" });
        let table = ui.table(id("backups"), (LEFT, 176.0, WIDE, 284.0), &[(head, 340.0), (String::new(), 380.0)], &rows, None);
        let works = !self.running && !self.backups.is_empty();
        let mut back = table.opened.filter(|_| works).map(|(i, _)| i);
        let buttons = [("restore", self.t("Restore"), works), ("backups folder", self.t("Open"), true)];
        match self.buttons(ui, LEFT, 470.0, &buttons) {
            Some("restore") => back = Some(table.chosen),
            Some(_) => {
                let _ = std::fs::create_dir_all(self.paths.save_backups());
                self.acts.push(Act::Open(self.paths.save_backups().to_string_lossy().into_owned()));
            }
            None => {}
        }
        if let Some(b) = back.and_then(|i| self.backups.get(i)) {
            match saves::restore(&folder, &self.paths.save_backups(), &b.dir) {
                Ok(()) => self.say(&format!("Restored the backup of {}.", time::said(&saves::when(&b.dir).0))),
                Err(e) => self.fail(&e),
            }
            self.backups = saves::backups(&self.paths.save_backups());
        }
    }

    /// Every control with its keys and its controller's button.
    fn bindings_page(&mut self, ui: &mut Ui) {
        let pad = |i: usize| CONTROLS.get(i).and_then(|c| PADS.iter().position(|p| p.0 == c.name));
        let key = |i: usize, n: usize| CONTROLS.get(i).and_then(|c| self.bindings.inputs(c.control).get(n)).map_or(String::new(), |k| self.t(&input_label(*k)));
        // (Below the controls the key that lets go of the mouse.)
        let rows: Vec<Vec<String>> = (0..=CONTROLS.len())
            .map(|i| match CONTROLS.get(i) {
                Some(c) => vec![self.t(c.label), key(i, 0), key(i, 1), pad(i).map_or(String::new(), |p| self.bindings.pad(PADS[p].0).iter().map(|k| self.t(pad_label(*k, self.sony))).collect::<Vec<_>>().join(", "))],
                None => vec![self.t("Free the Mouse"), self.t(&input_label(Input::Key(self.bindings.release_key)))],
            })
            .collect();
        let heads = vec![(String::new(), 220.0), (self.t("Keyboard & Mouse"), 180.0), (self.t("Second Key"), 180.0), (self.t("Controller"), 145.0)];
        let table = ui.table(id("keys"), (LEFT, 58.0, WIDE, 402.0), &heads, &rows, None);
        let catch = |i: usize, column: usize| match (CONTROLS.get(i), column) {
            (None, _) => Some(Catching::Free),
            (_, 3) => pad(i).map(Catching::Pad),
            (_, 2) => Some(Catching::Key(i, 1)),
            _ => Some(Catching::Key(i, 0)),
        };
        let i = table.chosen;
        let bound = i < CONTROLS.len();
        let mut next = table.opened.and_then(|(i, column)| catch(i, column));
        let buttons = vec![
            ("change key", self.t("Change Key..."), true),
            ("second key", self.t("Second Key") + "...", bound),
            ("change button", self.t("Change Button..."), pad(i).is_some()),
            ("clear keys", self.t("Clear"), bound),
            ("reset keys", self.t("Reset Bindings"), true),
        ];
        match self.buttons(ui, LEFT, 470.0, &buttons) {
            Some("change key") => next = catch(i, 1),
            Some("second key") => next = catch(i, 2),
            Some("change button") => next = catch(i, 3),
            Some("clear keys") => {
                (0..2).rev().for_each(|slot| self.bindings.set_slot(CONTROLS[i].control, slot, None));
                self.write_bindings();
            }
            Some(_) => {
                self.bindings.reset();
                self.write_bindings();
                self.set("release_mouse", table::def("release_mouse").unwrap().default);
                self.bindings.mouse(&self.values);
                self.say("All keys and buttons are back to default.");
            }
            None => {}
        }
        self.catching = next.or(self.catching.take());
    }

    /// For tests: a page by its name.
    pub fn turn_to(&mut self, tab: &str) {
        self.tab = TABS.iter().position(|t| t.starts_with(tab)).unwrap_or(0);
        self.turned = true;
    }
    /// For tests: a setting as it is.
    pub fn value(&self, key: &str) -> String {
        self.values.get(key)
    }
    /// For tests: what is said at the bottom, and what is asked.
    pub fn said(&self) -> String {
        format!("{}{}", self.line(&None).0, self.ask.as_ref().map_or(String::new(), |a| format!(" [{}]", a.text.replace('\n', " / "))))
    }
    /// For tests: the save there is, and how many backups.
    pub fn saves_there(&self) -> String {
        let save = saves::current(&self.saves()).and_then(|s| s.stage);
        format!("{} and {} backups", save.as_deref().map_or("none".to_string(), saves::place), self.backups.len())
    }
    /// For tests: what is wrong with the game's folders.
    pub fn wrong(&self) -> String {
        self.wrong.join(" / ")
    }
}

/// The buttons of the bottom row, each by its words and how wide it usually is (wider where a language's words are longer): their words and widths so that all fit in the row. Where they don't as they are, they stand closer
/// around their words, the longest words in two lines if they must, and what room is left goes to Play first. `wide`: how wide words are, in Play's letters or in the others'.
fn in_a_row(l: &[(&str, f32)], wide: impl Fn(&str, bool) -> f32) -> Vec<(String, f32)> {
    let room = WIDE - 8.0 * (l.len() - 1) as f32;
    let of = |i: usize, t: &str| t.lines().map(|s| wide(s, i == 0)).fold(0.0, f32::max);
    let mut words: Vec<String> = l.iter().map(|b| b.0.to_string()).collect();
    let mut w: Vec<f32> = l.iter().enumerate().map(|(i, b)| b.1.max(of(i, b.0) + 24.0)).collect();
    if w.iter().sum::<f32>() > room {
        let around = |words: &[String]| words.iter().enumerate().map(|(i, t)| of(i, t) + 12.0).collect::<Vec<_>>();
        w = around(&words);
        while w.iter().sum::<f32>() > room {
            // (Broken where the two lines are as long as each other, or nearly.)
            let halves = |i: usize| words[i].match_indices(' ').map(|(at, _)| format!("{}\n{}", &words[i][..at], &words[i][at + 1..])).min_by(|a, b| of(i, a).total_cmp(&of(i, b)));
            let Some((i, t)) = (0..l.len()).filter(|i| !words[*i].contains('\n')).filter_map(|i| Some((i, halves(i)?))).max_by(|a, b| w[a.0].total_cmp(&w[b.0])) else { break };
            words[i] = t;
            w = around(&words);
        }
        let spare = (room - w.iter().sum::<f32>()).max(0.0);
        let plays = (l[0].1 - w[0]).clamp(0.0, spare / 2.0);
        let others = (spare - plays) / (l.len() - 1) as f32;
        w.iter_mut().enumerate().for_each(|(i, w)| *w += if i == 0 { plays } else { others });
    }
    words.into_iter().zip(w).collect()
}

/// A control's name by the button it is.
fn label_of(button: &str) -> &'static str {
    CONTROLS.iter().find(|c| c.name == button).map_or("", |c| c.label)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::words::Words;

    /// In every language each text fits where it stands: names in their column, helps and what is said on the one line, tabs and buttons in their rows. (With the system's letters, and with those that come along.)
    #[test]
    fn everything_fits_in_every_language() {
        let mut bad = Vec::new();
        let languages = Language::ALL.iter().flat_map(|l| l.variants()).map(|v| v.1).filter(|c| words::say(c, "Play").is_some());
        for l in languages {
            let own = crate::words::Own::new(Some(l));
            let mut fonts: Vec<(&str, Box<dyn Words>)> = vec![("system", crate::words::best(Some(l)))];
            if l != "ara" {
                fonts.push(("own", Box::new(own)));
            }
            for (which, f) in fonts {
                let t = |s: &str| words::say(l, s).unwrap_or_else(|| s.to_string());
                let wide = |s: &str| f.width(s, 1.0, false);
                let mut most = |what: &str, s: &str, room: f32| if wide(s) > room { bad.push(format!("{l} {which}: {what}, {:.0} of {room:.0}: {s}", wide(s))) };
                let (here, v) = (Here { rays: true, dlss: true, fsr: true, xess: true, ..Here::default() }, Values::default());
                for d in DEFS.iter().filter(|d| d.page != Page::None && d.shown != table::Shown::File && !d.key.ends_with("_dir")) {
                    most("name", &t(d.label), if d.kind == Kind::Toggle { 540.0 } else { LIST.0 - LEFT - 8.0 });
                    most("help", &table::help(d, &here, &t), WIDE * 1.9);
                    most("help", &table::help(d, &Here { dlss_failed: true, ..here.clone() }, &t), WIDE * 1.9);
                    table::values(d.key, &here, &v).iter().for_each(|e| most("value", &t(&e.1), LIST.1 - 30.0));
                }
                CONTROLS.iter().for_each(|c| most("control", &t(c.label), 208.0));
                for c in 1..=255u8 {
                    most("key", &t(&input_label(Input::Key(c))), 168.0);
                }
                (0..5).for_each(|b| most("mouse", &t(&input_label(Input::Mouse(b))), 168.0));
                (0..=0xBB20).filter_map(exit::said).collect::<BTreeSet<_>>().into_iter().for_each(|s| most("end", &t(s), WIDE));
                for s in ["Starts once in a window with default settings.", "Your PS4 trophy key, 32 digits. With it the game names its trophies.", "That is no trophy key. One has 32 digits from 0 to F.", "The game didn't close properly last time. Safe Mode may help.", "Settings chosen for your NVIDIA GeForce RTX 4090.",
                    LINKS[1].2, "Only used on an ultrawide screen.", "Turn on HDR in your system's display settings first.", "This graphics card has no ray tracing.", "The game already pauses in the background."] {
                    most("said", &t(s), WIDE);
                }
                most("trophy key", &t("PS4 Trophy Key (optional)"), LIST.0 - LEFT - 8.0);
                // (Beside the button that has them prepared.)
                for (s, b) in [("Not prepared yet, takes a few minutes", "Prepare Shaders"), ("Preparing shaders, 99 %", "Stop"), ("Ready, except for some shaders", "Stop")] {
                    most("shaders", &t(s), WIDE + LEFT - LIST.0 - 12.0 - (wide(&t(b)) + 20.0).max(96.0));
                }
                // (As they stand side by side, each with the room around it.)
                let row = |l: &[&str], around: f32, between: f32| l.iter().map(|s| wide(&t(s)) + around).sum::<f32>() + between * (l.len() - 1) as f32;
                let mut rows = vec![("tabs", row(&TABS, 14.0, 0.0), 756.0)];
                // (The row of every page at its fullest, laid out as it is: no word is cut, and it ends where the page does.)
                for third in ["Undo Update", "Update"] {
                    let l = ["Play", "Reset Settings...", "Open Logs", "Uninstall...", third, "Join the Discord", RESHELVE].map(&t);
                    let laid = in_a_row(&l.iter().map(|s| (s.as_str(), 120.0)).collect::<Vec<_>>(), |s, main| f.width(s, 1.0, main));
                    rows.push(("bottom row", laid.iter().map(|b| b.1).sum::<f32>() + 8.0 * (laid.len() - 1) as f32, WIDE + 0.1));
                    laid.iter().enumerate().flat_map(|(i, (s, w))| s.lines().map(move |s| (s, *w, i == 0))).for_each(|(s, w, main)| rows.push(("words of a button in the bottom row", f.width(s, 1.0, main), w - 8.0)));
                }
                rows.push(("keys", row(&["Change Key...", "Second Key", "Change Button...", "Clear", "Reset Bindings"], 12.0, 8.0) + wide("..."), WIDE));
                rows.push(("saves", row(&["Restore", "Open", "Import PS4 Save"], 12.0, 8.0) + wide("..."), WIDE));
                bad.extend(rows.into_iter().filter(|r| r.1 > r.2).map(|r| format!("{l} {which}: the {} are {:.0} wide, {:.0} fit", r.0, r.1, r.2)));
            }
        }
        assert!(bad.is_empty(), "{} don't fit:\n{}", bad.len(), bad.join("\n"));
    }
}
