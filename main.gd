extends Node2D
## Lets a person play: turns key presses into actions and shows the result.
## When a Python program connects, it plays instead and we watch.
## The town moves one step per key press. While you hide, time passes by itself.

const KEY_TO_ACTION := {
	KEY_UP: Town.Action.UP,
	KEY_DOWN: Town.Action.DOWN,
	KEY_LEFT: Town.Action.LEFT,
	KEY_RIGHT: Town.Action.RIGHT,
	KEY_SPACE: Town.Action.WAIT,
	KEY_E: Town.Action.USE_HOLE,
}

const HIDING_STEPS_PER_SECOND := 4.0

## Which stage to play. Change it in the Inspector (select the Main node).
@export_file("*.json") var config_path := "res://configs/stage_1.json"

var python := PythonPlayer.new()
var town: Town
var town_seed := 0
var nights_played := 0
var nights_survived := 0
var _time_until_step := 0.0

@onready var view: TownView = $TownView
@onready var hud: Label = $Hud


## Godot calls this once, when the scene is ready.
func _ready() -> void:
	if not python.listen():
		push_warning("Python cannot connect: another copy of the game is running.")
	_start_town(randi_range(0, 9999))


## Godot calls this every frame. `delta` is the seconds since the last one.
func _process(delta: float) -> void:
	python.update(delta)
	if python.is_playing():
		town = python.town
		_refresh_screen()
	elif not town.survivors[0].is_exposed() and not town.is_over():
		_pass_time(delta)


## While you are hidden, or dead with others still alive, there is nothing to press.
func _pass_time(delta: float) -> void:
	_time_until_step -= delta
	if _time_until_step <= 0.0:
		_play_step(Town.Action.WAIT)
		_refresh_screen()


## Godot calls this when a key is pressed, released or held down.
func _unhandled_key_input(event: InputEvent) -> void:
	if not event.is_pressed():
		return
	var key: Key = event.keycode
	if python.is_playing():
		if key == KEY_V and not event.is_echo():
			view.show_sight = not view.show_sight
	elif key in KEY_TO_ACTION and not town.is_over():
		_play_step(KEY_TO_ACTION[key])
	elif not event.is_echo():  # ignore these while a key is held down
		match key:
			KEY_N: _start_town(randi_range(0, 9999))
			KEY_R: _start_town(town_seed)
			KEY_V: view.show_sight = not view.show_sight
	_refresh_screen()


func _start_town(new_seed: int) -> void:
	town_seed = new_seed
	town = Town.new(TownConfig.load_file(config_path))
	town.reset(town_seed)
	_refresh_screen()


func _play_step(action: int) -> void:
	# You control the first survivor. Any others just wait.
	var actions: Array[int] = []
	actions.resize(town.survivors.size())
	actions.fill(Town.Action.WAIT)
	actions[0] = action
	town.step(actions)
	_time_until_step = 1.0 / HIDING_STEPS_PER_SECOND

	if town.is_over():
		nights_played += 1
		if town.living_count() > 0:
			nights_survived += 1


func _refresh_screen() -> void:
	view.show_town(town)
	var parts := [_describe_time(), _describe_survivors(), "\n".join(town.events)]
	if python.is_playing():
		parts.append("Python is playing\nV  zombie sight")
	else:
		parts.append("Town %d\nSurvived %d of %d" % [town_seed, nights_survived, nights_played])
		parts.append("Arrows  move\nSpace  wait\nE  enter or leave hole\n"
				+ "N  new town\nR  replay this town\nV  zombie sight")
	hud.text = "\n\n".join(parts)


func _describe_survivors() -> String:
	var lines: Array[String] = []
	for i in town.survivors.size():
		lines.append(_describe_survivor(i + 1, town.survivors[i]))
	return "\n\n".join(lines)


func _describe_survivor(number: int, survivor: Survivor) -> String:
	var place := "in the hole" if survivor.is_hidden else "outside"
	if not survivor.is_alive:
		place = "starved" if survivor.has_starved else "killed"
	var text := "Survivor %d: %s" % [number, place]
	if not survivor.is_alive:
		return text
	if town.config.day_rations + town.config.night_rations > 0:
		text += "\n  rations eaten: %d" % survivor.rations
	if town.config.starting_energy > 0:
		text += ", energy: %d" % ceili(survivor.energy)
	if survivor.axe_swings > 0:
		text += "\n  has an axe"
	if survivor.zombies_killed + survivor.survivors_killed > 0:
		text += "\n  killed: %d zombies, %d survivors" % [survivor.zombies_killed, survivor.survivors_killed]
	if survivor.price_steps_left > 0:
		text += "\n  pays: hungrier for %d steps" % survivor.price_steps_left
	if town.config.smell_range > 0:
		text += "\n  smell: %d%%" % roundi(survivor.smell * 100)
		if not survivor.trail.is_empty():
			var latest: Array = survivor.trail[0]
			text += ["  (colder)", "", "  (warmer)"][latest[1] + 1] if latest[2] else "  (blocked)"
	return text


func _describe_time() -> String:
	if town.living_count() == 0:
		return "Died on step %d." % town.steps_taken
	if town.is_over():
		return "Dawn. %d of %d survived." % [town.living_count(), town.survivors.size()]
	var day := "" if town.config.days == 1 else " %d of %d" % [town.current_day(), town.config.days]
	if town.is_night():
		return "NIGHT%s: %d steps until dawn" % [day, town.steps_left_in_phase()]
	return "DAY%s: %d steps until dark" % [day, town.steps_left_in_phase()]
