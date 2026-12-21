# Recognition samples and coverage

The CLI's `capabilities` command reads the default catalog without connecting
to the emulator. Check the version attached to each sample before use.

`unit_templates_18_647_5.json` covers the 18.647.5 (180647006) army page,
including the `army` and `army_hero` surfaces. It has no battle-bar entries.
The [October pilot](../../docs/planning/PILOT_BATCH_0_1.md) verified the
round trip to the army page. Deployment still needs its own evidence.

`unit_templates.json` is a versioned list of *observed portraits*, not a list of
unlocked or fully supported units. Its crops came from Clash of Clans
18.600.7 (versionCode 180600008) in MuMu at a 1280 × 720 baseline. Each entry
records its source frame, crop, surface, and card state. The corresponding
sanitized source fixtures are in `tests/fixtures/`; the original runtime frames
are under the ignored `reports/` directory. The unit registry in
`unit_catalog.py` is broader than these samples by design.

`unit_templates_18_647_2.json` is a separate catalog for the observed 18.647.2
My Army page. Its active-card crops cover electro dragon, dragon, baby dragon,
balloon, lightning spell, earthquake spell, and the three visible siege machines.
The large Grand Warden, Dragon Duke, Minion Prince, and Archer Queen cards have
face and colour samples backed by separate in-game name panels. The source is
`reports/completion-20261015/probes/20261015-175448-tap/frames/00002-after.png`;
the sanitized replay is `tests/fixtures/army_current_18_647_2_20261015.png`.
Separate selected-card and army frames in `tests/fixtures/` check all four
heroes and three siege portraits. Their identities are supported by the
18.647.2 information panels in `reports/completion-20261015/probes/`.
The current siege header sample verifies all three `x1` counts independently.
The separate 18.647.2 `battle` entries cover the initial scout bar's four
troops, Sky Wagon, four heroes and two spells. They were cropped from
`reports/completion-20261015/vision-collect-001-session/frames/00008-scout-camera-ready.png`;
the later `00009-vision-collection-exit-fresh.png` supplies the independent,
HUD-only replay in `tests/fixtures/battle_bar_heldout_18_647_2_20261015.png`.
These samples only establish portrait identity. Consult the separate state
fixtures and the [progress record](../../docs/PROGRESS.md) for deployment,
spent cards and hero abilities.

The table below describes the original 18.600.7 catalog.

| Surface | Sampled IDs | Independent replay evidence | Remaining gaps |
| --- | --- | --- | --- |
| `army` | `meteor_golem`, `bowler`, `wall_breaker`, `archer`; `totem_spell`, `overgrowth_spell`, `revival_spell`, `freeze_spell`; large cards for `grand_warden`, `dragon_duke`, `minion_prince`, `archer_queen`; one `siege_barracks` card | A second real My Army frame (`tests/fixtures/army_current_second_frame_20260926.png`) checks troop/spell cards. Two separately captured, sanitized left panels (`army_heroes_first_frame_20260926.png` and `army_heroes_second_frame_20260926.png`) verify hero identity independently of column and 12/12 pet/equipment fingerprints. In both the template-source confirmation frame and a separately captured My Army frame, `test_army_manifest.py` reads all three visible siege quantities as `x1`; only the red first portrait matches the separately named `siege_barracks` picker information panel. | The other two siege identities remain unknown, so siege coverage is incomplete. Siege levels and availability are unknown; a visible card and `3/3` capacity do not prove either. No independent all-unit catalog scan, selected/gray cards, or editor `+`/`−` controls. Hero samples cover only the observed skins/animation range. |
| `battle` | The same four troops; `grand_warden`, `dragon_duke`, `minion_prince`, `archer_queen`; `totem_spell`, `overgrowth_spell`, `revival_spell`, `freeze_spell` | A later candidate frame in `reports/daily-smoke-2/20260926-155242-563854-422f2415/frames/00013-battle-candidate.png` and a changed camera frame in `tests/fixtures/zoomed_battle_bar_20260926.png` retain the four troop identities/counts. The scrolled battle bar has three separate sanitized captures in `tests/fixtures/swiped_battle_bar_*_20260926.png`: four spell borders/identities persist; one frame's low-confidence `x1` remains unknown rather than filled from other frames. | Other units, spent/gray cards, additional shifted bar pages, and same-portrait clan reinforcements lack independent identity samples. |
| `editor` / `picker` | None complete | Real UI frames are in `reports/live-army-probe/frames/` and `reports/live-army-editor-probe/frames/`. Large hero samples also recognize two visible saved-editor portraits, but the third remains unknown. | No complete editor or picker identity/control coverage. Automatic edits must report unavailable before mutation. |

The source frame matching its own crop is only a sanity check. It is **not**
independent validation. No sample proves a card's level, unlock status, current
activity, or quantity; these require their own current-frame evidence. In
particular, a catalogued event troop is not automatically available. Changed
hero equipment/pets are not part of a hero's identity. The large hero matcher
requires both a face template and an upper-card visual profile. If the
connected client version differs from the manifest, named template identity is
unavailable.

The currently observed `revival_spell` card was confirmed through the game's
information panel as `3级复苏法术` in
`reports/live-army-editor-probe/frames/00002-army-spell-info-after.png`.
`meteor_golem` is a permanent troop in this client, but its card identity has
only visual sample evidence; no direct in-game information panel capture has
yet independently confirmed the name. The production implementation must keep
that evidence distinction visible.

`village_type_provenance.json` records the positive Home Village and Builder
Base anchors, including the Home Village attack-button variant with stars.
Those templates guard navigation; absence of a Builder Base match alone cannot
establish Home Village.
