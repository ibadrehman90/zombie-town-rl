class_name Survivor
extends RefCounted
## Someone trying to live until dawn. An agent (or you) chooses their actions.

var cell: Vector2i
var is_alive := true
var is_hidden := false
## True if their last move failed in the dark.
var has_stumbled := false
## How many rations they have collected.
var rations := 0
## Falls every step when the stage has hunger. At 0 they starve.
var energy := 0.0
var has_starved := false

## How many zombies they can still kill with their axe. 0 means they have none.
var axe_swings := 0
var zombies_killed := 0
var survivors_killed := 0
## How much longer they pay for that with faster hunger. See murder_hunger in the config.
var price_steps_left := 0

## How strongly they smell food: 0 is nothing, 1 is one step away.
var smell := 0.0
## The moves they tried since they last ate, newest first. Each one is [the direction,
## whether the smell got stronger (1), weaker (-1) or neither (0), and whether the
## move worked]. Walls and stumbling in the dark make a move fail.
var trail: Array = []

## What the last step was worth. See the rewards in town.gd.
var reward := 0.0


func _init(start_cell: Vector2i) -> void:
	cell = start_cell


## Can zombies see and attack this survivor?
func is_exposed() -> bool:
	return is_alive and not is_hidden
