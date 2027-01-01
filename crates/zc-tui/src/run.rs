//! The only module that talks to a terminal.
//!
//! Everything decidable lives in `state` and `frame` and is unit-tested
//! headless. This file translates crossterm events into `Key` values, paints
//! the lines it gets back, and guarantees the terminal is restored on every
//! exit path — including a panic, which is why the guard is a `Drop` type.

use crate::frame::{body_height, frame, View};
use crate::state::{on_key, Action, Key, State};
use crossterm::event::{self, Event, KeyCode, KeyEvent, KeyEventKind, KeyModifiers};
use crossterm::{cursor, execute, queue, terminal};
use std::io::Write;
use zc_report::charset::Charset;
use zc_report::{best_per_model_indices, rank_by, Report};

/// Restores the terminal however we leave.
///
/// A panic inside the loop would otherwise strand the user in raw mode on the
/// alternate screen, with no echo and no prompt — the single worst way for a
/// tool like this to fail, and the reason a default-on TUI needs this to be
/// unconditional rather than a tidy-up at the end of `run`.
struct Restore;

impl Drop for Restore {
    fn drop(&mut self) {
        let _ = terminal::disable_raw_mode();
        let _ = execute!(
            std::io::stdout(),
            terminal::LeaveAlternateScreen,
            cursor::Show
        );
    }
}

fn to_key(e: KeyEvent) -> Option<Key> {
    // Windows reports key releases as well as presses; acting on both would
    // move the cursor two rows per keystroke.
    if e.kind == KeyEventKind::Release {
        return None;
    }
    if e.modifiers.contains(KeyModifiers::CONTROL) && matches!(e.code, KeyCode::Char('c')) {
        return Some(Key::Quit);
    }
    Some(match e.code {
        KeyCode::Up => Key::Up,
        KeyCode::Down => Key::Down,
        KeyCode::PageUp => Key::PageUp,
        KeyCode::PageDown => Key::PageDown,
        KeyCode::Home => Key::Home,
        KeyCode::End => Key::End,
        KeyCode::Enter => Key::Enter,
        KeyCode::Esc => Key::Esc,
        KeyCode::Backspace => Key::Backspace,
        KeyCode::Char('/') => Key::Slash,
        KeyCode::Char(c) => Key::Char(c),
        _ => return None,
    })
}

/// Vim keys, but only outside the filter — inside it they are text.
fn vim_key(k: Key, filtering: bool) -> Key {
    if filtering {
        return k;
    }
    match k {
        Key::Char('j') => Key::Down,
        Key::Char('k') => Key::Up,
        Key::Char('g') => Key::Home,
        Key::Char('G') => Key::End,
        other => other,
    }
}

/// Indices into `r.models`, after the `a` toggle, the filter and the sort.
///
/// Recomputed on every keystroke rather than cached: the row set is at most a
/// few hundred entries, and a cache invalidated on four different state
/// changes is a bug waiting for the fifth.
/// Returns the rows to show, and how many the current view holds *before* the
/// filter — the footer's denominator. Using the report's own total there was
/// wrong in one view or the other, since `a` changes what "all of them" means.
pub fn visible_rows(r: &Report, s: &State) -> (Vec<usize>, usize) {
    let mut idx: Vec<usize> = (0..r.models.len()).collect();
    if !s.show_all {
        idx = best_per_model_indices(&r.models, &idx);
    }
    let unfiltered = idx.len();
    if !s.filter.is_empty() {
        let needle = s.filter.to_ascii_lowercase();
        idx.retain(|&i| r.models[i].model_id.to_ascii_lowercase().contains(&needle));
    }
    idx.sort_by_key(|&i| rank_by(&r.models[i], s.sort));
    (idx, unfiltered)
}

pub fn run(r: &Report, cs: Charset) -> std::io::Result<()> {
    let mut out = std::io::stdout();
    terminal::enable_raw_mode()?;
    execute!(out, terminal::EnterAlternateScreen, cursor::Hide)?;
    let _guard = Restore;

    let view = View::from_report(r);
    let mut s = State::new(0);
    // What the terminal currently shows, and the size it was drawn for.
    // Empty means unknown, which forces a full repaint.
    let mut shown: Vec<String> = Vec::new();
    let mut shown_at = (0, 0);

    loop {
        let (w, h) = terminal::size().unwrap_or((80, 24));
        let (w, h) = (w as usize, h as usize);
        let (rows, total) = visible_rows(r, &s);
        s.set_len(rows.len());
        s.scroll_into_view(body_height(h));
        if shown_at != (w, h) {
            shown.clear();
            shown_at = (w, h);
        }

        let lines = frame(&view, &rows, total, &s, cs, w, h);
        let mut buf = Vec::new();
        paint(&mut buf, &shown, &lines)?;
        // One write, so a full frame is not split by stdout's line buffer.
        out.write_all(&buf)?;
        out.flush()?;
        shown = lines;

        // Take every key already waiting before painting again: a held key on
        // a slow link otherwise queues one frame per repeat. The row set is
        // refreshed between keys, so each acts on the state it would have
        // seen with a frame in between. Bounded, so a flood still paints.
        let mut waiting = true;
        let mut taken = 0;
        while waiting {
            match event::read()? {
                Event::Key(k) => {
                    if let Some(key) = to_key(k) {
                        // Resolve against the filter state *before* the borrow,
                        // so 'j' is a cursor move when navigating and a letter
                        // when typing a search.
                        let key = vim_key(key, s.filtering);
                        if on_key(&mut s, key) == Action::Quit {
                            return Ok(());
                        }
                        s.set_len(visible_rows(r, &s).0.len());
                        s.scroll_into_view(body_height(h));
                    }
                }
                // The terminal may have reflowed or cleared what was there,
                // even if it ends up the same size. Draw everything again.
                Event::Resize(_, _) => shown.clear(),
                _ => {}
            }
            taken += 1;
            waiting = taken < 256 && event::poll(std::time::Duration::ZERO)?;
        }
    }
}

/// Write what turns the screen `old` into `new`: only the lines that differ,
/// or everything when `old` is not a frame of the same height.
///
/// Whole lines, never spans inside one: a span needs the column a character
/// landed on, and some terminals draw the dots two columns wide.
fn paint(out: &mut impl Write, old: &[String], new: &[String]) -> std::io::Result<()> {
    let full = old.len() != new.len();
    if full {
        queue!(out, terminal::Clear(terminal::ClearType::All))?;
    }
    for (i, l) in new.iter().enumerate() {
        if full {
            if l.is_empty() {
                continue;
            }
        } else if old[i] == *l {
            continue;
        }
        queue!(out, cursor::MoveTo(0, i as u16))?;
        // Before the text, not after: after a line that fills the window the
        // cursor sits on the last column, and erasing there eats it.
        if !full && !same_width_ascii(&old[i], l) {
            queue!(out, terminal::Clear(terminal::ClearType::UntilNewLine))?;
        }
        out.write_all(l.as_bytes())?;
    }
    Ok(())
}

/// True when `new` certainly covers every cell `old` drew.
fn same_width_ascii(old: &str, new: &str) -> bool {
    old.is_ascii() && new.is_ascii() && new.len() >= old.len()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Inside the filter every printable key is text, so a user typing "gj"
    /// while searching must not jump the cursor.
    #[test]
    fn vim_keys_are_text_inside_the_filter() {
        assert_eq!(vim_key(Key::Char('j'), false), Key::Down);
        assert_eq!(vim_key(Key::Char('k'), false), Key::Up);
        assert_eq!(vim_key(Key::Char('G'), false), Key::End);
        assert_eq!(vim_key(Key::Char('j'), true), Key::Char('j'));
        assert_eq!(vim_key(Key::Char('G'), true), Key::Char('G'));
    }

    /// Windows reports releases as well as presses; acting on both would move
    /// the cursor two rows per keystroke.
    #[test]
    fn a_key_release_is_ignored() {
        let mut e = KeyEvent::new(KeyCode::Down, KeyModifiers::NONE);
        e.kind = KeyEventKind::Release;
        assert_eq!(to_key(e), None);
        let mut e = KeyEvent::new(KeyCode::Down, KeyModifiers::NONE);
        e.kind = KeyEventKind::Press;
        assert_eq!(to_key(e), Some(Key::Down));
    }

    /// Ctrl-C must reach the state machine as a quit from any mode. A user who
    /// cannot find the exit is the worst failure a default-on TUI has.
    #[test]
    fn ctrl_c_maps_to_quit() {
        let e = KeyEvent::new(KeyCode::Char('c'), KeyModifiers::CONTROL);
        assert_eq!(to_key(e), Some(Key::Quit));
        // Plain 'c' is not a quit.
        let e = KeyEvent::new(KeyCode::Char('c'), KeyModifiers::NONE);
        assert_eq!(to_key(e), Some(Key::Char('c')));
    }

    /// A terminal just big enough to check `paint`: cursor moves, erases, text.
    struct Screen(Vec<Vec<char>>, usize, usize);
    impl Screen {
        fn new(w: usize, h: usize) -> Screen {
            Screen(vec![vec!['#'; w]; h], 0, 0)
        }
        fn feed(&mut self, b: &[u8]) {
            let s = std::str::from_utf8(b).unwrap();
            let mut it = s.chars();
            while let Some(c) = it.next() {
                if c != '\x1b' {
                    assert!(self.2 < self.0[0].len(), "wrote past the width");
                    self.0[self.1][self.2] = c;
                    self.2 += 1;
                    continue;
                }
                assert_eq!(it.next(), Some('['));
                let mut arg = String::new();
                let end = loop {
                    let c = it.next().unwrap();
                    if c.is_ascii_alphabetic() {
                        break c;
                    }
                    arg.push(c);
                };
                match end {
                    'H' => {
                        let (y, x) = arg.split_once(';').unwrap();
                        self.1 = y.parse::<usize>().unwrap() - 1;
                        self.2 = x.parse::<usize>().unwrap() - 1;
                    }
                    'J' => self.0.iter_mut().flatten().for_each(|c| *c = ' '),
                    // A cursor past the last column erases the last one, as
                    // xterm does.
                    'K' => {
                        let x = self.2.min(self.0[0].len() - 1);
                        self.0[self.1][x..].iter_mut().for_each(|c| *c = ' ');
                    }
                    other => panic!("unexpected sequence {other}"),
                }
            }
        }
    }

    /// Repainting only what changed must leave the screen exactly as drawing
    /// the whole frame would, for any pair of frames.
    #[test]
    fn a_partial_repaint_matches_a_full_one() {
        let (w, h) = (12usize, 6usize);
        let mut x = 1u64;
        let mut rnd = |n: u64| {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (x >> 33) % n
        };
        let mut partial = Screen::new(w, h);
        let mut old: Vec<String> = Vec::new();
        for _ in 0..5000 {
            let new: Vec<String> = (0..h)
                .map(|i| match rnd(3) {
                    0 if !old.is_empty() => old[i].clone(),
                    _ => (0..rnd(w as u64 + 1))
                        .map(|_| ['a', ' ', '\u{25cf}', '\u{2500}', '>'][rnd(5) as usize])
                        .collect::<String>()
                        .trim_end()
                        .to_string(),
                })
                .collect();
            let mut b = Vec::new();
            paint(&mut b, &old, &new).unwrap();
            partial.feed(&b);
            let mut whole = Screen::new(w, h);
            let mut b = Vec::new();
            paint(&mut b, &[], &new).unwrap();
            whole.feed(&b);
            assert_eq!(partial.0, whole.0);
            old = new;
        }
    }

    #[test]
    fn an_unchanged_frame_writes_nothing() {
        let f = vec!["a".to_string(), String::new()];
        let mut b = Vec::new();
        paint(&mut b, &f, &f).unwrap();
        assert!(b.is_empty());
    }
}
