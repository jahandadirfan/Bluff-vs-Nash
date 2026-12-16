# Bluff advisor — app design

Mockup: https://claude.ai/artifact/MxpFouDmwkHDuFrsrV8tWC (New game, Live advisor, Tag a tell, Call revealed, Friend
dossier). Decisions: D26 (house rules), D27 (engine), D28 (PWA), D29 (advisor pivot, Nash–Shark dial, tell tags).

You play with real cards. Only you use the app. You enter what happens, and it recommends your moves and learns each
friend over time.

## Screens

| Screen | What it does |
|---|---|
| New game | Seats in turn order, tap who starts. Enter your hand on a 13-rank grid: tap to add, suits ignored. |
| Live advisor | Seat strip with card counts, whose turn it is highlighted. The current claim and its tags. **Your turn:** bluff chance with its breakdown (card count, the friend's habits, tells), the recommendation with its action mix, the reason, the **Nash–Shark dial** and its risk line, then record what you did. **A friend's turn:** one-tap entry (added 1–4, passed, called) and "+ Tag a tell (optional)". |
| Tag a tell | 12 realistic tags in four groups, plus your own. Multi-select. Skip is as easy as Save. Explains that tags lock at the reveal. |
| Call revealed | Tap the ranks that were flipped. The verdict, who takes the stack and who leads are worked out for you. Shows what the advisor predicted and its season record, and that the tags counted. |
| Friend dossier | Play style. Habits with likely ranges, corrected for plays nobody called. Each tell rated Real / Too few / No signal, with its evidence. "How Shark plays them". |

## How it works

**Tracker.** It builds your `HouseObservation` from your inputs. Inputs are checked against the house engine (D27):
whose turn it is, legal sizes, the round's rank. Impossible entries are flagged, such as a fifth 7 when four are
accounted for. Undo works anywhere. Your own hand updates itself:
- your plays leave it;
- when you pick up a stack, the app already knows your own cards in it and any revealed ones, and asks only for the
  rest.

**Card counting and belief.** A particle filter keeps a few thousand full deals that fit everything entered: your
hand, revealed cards, which stacks went to whom, the set-aside cards, and hand sizes. Each new entry reweights or drops
particles, and new ones are drawn when too few remain. The bluff chance of the current claim is the weighted share of
particles in which it is a lie. Friend profiles and tells move the weights.

**Recommender.** For each legal move: simulate the rest of the round, or a few turns ahead, over the particles, with
every friend played by their profile model. Score moves by expected place.
- **Nash end:** the blueprint (A2). Until it exists, a safe heuristic: call only near-certain lies, bluff at a fixed
  low rate.
- **Shark end:** best response to the profiles.
- **Effective mixing weight** = dial × confidence (D29).
- **Risk line:** the expected loss of the recommended move if the profiles are wrong (evaluated against the Nash
  model).

**Friend profiles (A4).** Bayesian habit rates per situation bucket. Whether a play was a bluff is seen only when it
is called, so bluff rates come from a model that accounts for unchecked plays (EM over the particle beliefs), not from
revealed plays alone. Play styles come from clustering profiles. Change-points catch a friend whose style has shifted.

**Tells.** A hierarchical log-odds effect per (friend, tag), shrunk toward the tag's effect across friends. An untagged
play counts as unknown, not as "no tell". Tags lock at the reveal (D29).

## Architecture

- **Client:** React + TypeScript + Vite PWA, installable. It keeps the game being entered in IndexedDB, so a dropped
  connection never loses a hand.
- **Server:** FastAPI on a small host. It runs the tracker, particle filter and recommender in Python with the house
  engine, and stores games, tags and profiles in SQLite. It is just your account: one user, simple login.
- **Message types** are generated from the server's pydantic models.
- **Offline (later):** if there's no signal at the table, the phone keeps recording and the server catches up
  afterwards. Fully on-device recommendations would mean porting the engine (TypeScript or Pyodide).

## Build order

1. Tracker: inputs → observation, legality checks, undo, own-hand bookkeeping. Tested against replayed engine games:
   feed one player's view of a logged game and compare it with `observe()`.
2. Particle filter and card counting, checked for calibration on simulated games where the truth is known.
3. A first recommender (heuristic Nash end + simulation) and the dial. ✅ D32
4. API and PWA screens, then a real game night.
5. Tags and profiles (A4); then the blueprint (A2) replaces the heuristic Nash end.
