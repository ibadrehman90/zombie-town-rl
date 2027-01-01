# Pictures

Every picture here can be replaced by your own. Save it in this folder as a `.png` with the same name, for
example `zombie.png`. It is used instead of `zombie.svg`, which stays as a spare. Then click on the Godot
window, wait a moment while it imports the picture, and press play.

| Name | What it is |
|---|---|
| `survivor_1`, `survivor_2` | the survivors. A third is the first one in blue, until you add `survivor_3` |
| `zombie`, `zombie_2`, `zombie_3`, ... | as many different zombies as you like, numbered without gaps |
| `grave` | a survivor who died |
| `hole` | the hiding place, seen from above |
| `ration`, `night_ration` | food, and night food that gives more energy |
| `axe`, `axe_box` | an axe in the hand, handle at the bottom left, and the box it is found in |
| `grass` | one square of ground. It is darkened at night, so make it a day picture |

**A picture with a plain white background, or with a lot of empty space?** This makes it ready to use:

    python art/cut_out.py art/my-zombie.jpg zombie

- **Square**, 256 by 256 pixels or more. Another shape gets stretched.
- **Transparent background**, except for `grass`.
- Figures should **face right**. They are mirrored when they walk left.
- Fill most of the square, with the feet near the bottom.

`view/town_view.gd` draws them. Nothing here changes the rules, or what an agent sees.
