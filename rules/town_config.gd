class_name TownConfig
extends RefCounted
## Every number that defines a stage. The values live in configs/*.json, so an
## experiment can change the world without changing any code.

var grid_size: int
var survivor_count: int
var zombie_count: int
var hole_count: int

## Rations lying around when a day begins: a random number from the first to the
## second. Make them equal for the same amount every day.
var day_rations_min: int
var day_rations: int
## Extra rations that appear at dusk, together with the zombies.
var night_rations: int
## Chance that a day has no food, and only its night does. The other days then have food
## and their nights bring nothing new, only what was left. The first day always has food. 0 means there are no famines:
## every day and every night has its rations.
var famine_chance: float
## Points for collecting a ration. 0 when food should matter only through hunger.
var ration_reward: float
## Points lost for each day step spent in a hole. 0 means hiding by day is free.
var day_hiding_penalty: float

## Energy at the start of a night. It falls every step, and at 0 you starve.
## 0 here means there is no hunger in this stage.
var starting_energy: int
## Energy gained from one ration, and from one that appeared at night.
var ration_energy: int
var night_ration_energy: int
## Nobody can store more energy than this. 0 means there is no limit.
var max_energy: int
## Energy used per step while resting in a hole. Outside it is always 1.
var energy_per_step_in_hole: float
## How many cells away food can be smelled. 0 means there is no smell: agents are
## then shown exactly where the nearest rations are.
var smell_range: int

## How many days, each followed by a night, one episode lasts.
var days: int
## Wake up somewhere else each morning: another hole, another place. Energy carries over.
var new_town_every_day: bool
var day_steps: int
var night_steps: int

## Chance that a survivor's move works in the dark.
var night_move_chance: float
## Chance that a zombie moves on its turn.
var zombie_move_chance: float
## How many cells away a zombie can notice a survivor.
var zombie_sight: int
## Zombies appear at least this many cells from every survivor.
var zombie_spawn_distance: int

## Boxes with an axe. They appear once a night, when a survivor is outside and there is no
## free hole. 0 means there are no axes.
var axe_boxes: int
## Boxes with an axe that lie around from the morning on, whoever is in the hole.
var day_axe_boxes: int
## How many zombies one axe can kill. It is gone in the morning.
var axe_swings: int
## Can someone with an axe kill the one in a hole, and take their place?
var axe_can_kill_survivors: bool
## A zombie killed with an axe drops food with this much energy. 0 means it drops nothing.
var zombie_food_energy: int
## The price of killing another survivor: energy falls this many times as fast, for this
## many steps. 1 means there is no price.
var murder_hunger: float
var murder_hunger_steps: int


static func load_file(path: String) -> TownConfig:
	var settings = JSON.parse_string(FileAccess.get_file_as_string(path))
	assert(settings is Dictionary, "Could not read a config from " + path)

	# A misspelled or forgotten setting should stop us now, not quietly ruin
	# an experiment.
	var config := TownConfig.new()
	var expected := config._setting_names()
	for setting in settings:
		assert(setting in expected, "Unknown setting '%s' in %s" % [setting, path])
	for setting in expected:
		assert(setting in settings, "Missing setting '%s' in %s" % [setting, path])
		config.set(setting, settings[setting])
	return config


## The names of the variables declared above.
func _setting_names() -> Array[String]:
	var names: Array[String] = []
	for property in get_property_list():
		if property.usage & PROPERTY_USAGE_SCRIPT_VARIABLE:
			names.append(property.name)
	return names
