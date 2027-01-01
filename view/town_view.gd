class_name TownView
extends Node2D
## Draws a Town. It only reads the town and never changes it, so this file could
## be replaced (by better art, or 3D) without affecting the rules.
##
## The pictures are in art/. To use your own, see art/README.md.

const VIEW_SIZE := 768.0
## How long a figure takes to walk to the next cell. Shorter than a step when watching.
const WALK_SECONDS := 0.15
const DAY_TINT := Color.WHITE
const NIGHT_TINT := Color(0.45, 0.55, 0.8)
## The other squares of the checkerboard are a little darker.
const CHECKER_SHADE := 0.94
## How much of a cell a standing figure fills.
const FIGURE_SIZE := 1.05
const SIGHT_COLOR := Color(0.9, 0.2, 0.2, 0.2)
const ENERGY_BACK := Color(0, 0, 0, 0.55)
const ENERGY_FULL := Color("6fcf57")
const ENERGY_LOW := Color("e5484d")
## With more survivors than pictures, the pictures are used again in another color.
const REUSED_TINT := Color(0.55, 0.8, 1.0)

## Shade the cells where a zombie would notice an exposed survivor.
var show_sight := false
var _town: Town
var _cell_size: float
var _art := {}
var _survivor_art: Array[String] = ["survivor_1"]  # and survivor_2, survivor_3... if they are there
var _zombie_art: Array[String] = ["zombie"]  # the same
var _walkers := {}  # a Survivor or Zombie, and its Walker
var _last_step := -1


## Where a figure is drawn while it walks from one cell to the next.
class Walker:
	var from: Vector2
	var to: Vector2
	var progress := 1.0
	var faces_left := false

	func place() -> Vector2:
		return from.lerp(to, progress)


func _ready() -> void:
	texture_filter = CanvasItem.TEXTURE_FILTER_LINEAR_WITH_MIPMAPS
	for art_name in ["survivor_1", "zombie", "hole", "ration", "night_ration", "grave", "grass", "axe", "axe_box"]:
		_art[art_name] = _load_art(art_name)
	_load_numbered_art("survivor", _survivor_art)
	_load_numbered_art("zombie", _zombie_art)


## Adds name_2, name_3 and so on to `list`, for as many as there are.
func _load_numbered_art(first_name: String, list: Array[String]) -> void:
	while _find_art("%s_%d" % [first_name, list.size() + 1]) != "":
		var art_name := "%s_%d" % [first_name, list.size() + 1]
		_art[art_name] = _load_art(art_name)
		list.append(art_name)


## Your own picture (.png) goes before the one that came with the project (.svg).
func _find_art(art_name: String) -> String:
	for ending in ["png", "svg"]:
		var path := "res://art/%s.%s" % [art_name, ending]
		if ResourceLoader.exists(path):
			return path
	return ""


func _load_art(art_name: String) -> Texture2D:
	var path := _find_art(art_name)
	if path == "":
		push_warning("There is no picture art/%s.png or .svg" % art_name)
		return PlaceholderTexture2D.new()
	return _with_smaller_copies(load(path))


## Adds mipmaps: smaller copies, so a big picture stays smooth when drawn small.
func _with_smaller_copies(texture: Texture2D) -> Texture2D:
	var image := texture.get_image()
	if image == null or image.is_empty():  # when the game runs without a screen
		return texture
	if image.is_compressed():
		image.decompress()
	image.generate_mipmaps()
	return ImageTexture.create_from_image(image)


func show_town(town: Town) -> void:
	var is_next_step := town == _town and town.steps_taken == _last_step + 1
	# A reset town is the same object, with new figures in it.
	var has_new_figures := not _walkers.has_all(_figures_in(town))
	if town != _town or town.steps_taken != _last_step or has_new_figures:
		_town = town
		_last_step = town.steps_taken
		_cell_size = VIEW_SIZE / town.config.grid_size
		_move_walkers(is_next_step)
	queue_redraw()  # asks Godot to call _draw()


func _figures_in(town: Town) -> Array:
	var figures := []
	figures.append_array(town.survivors)
	figures.append_array(town.zombies)
	return figures


func _move_walkers(is_next_step: bool) -> void:
	var old := _walkers
	_walkers = {}
	for figure in _figures_in(_town):
		var walker: Walker = old.get(figure, Walker.new())
		var cell := Vector2(figure.cell)
		# Only a step to a neighbouring cell is a walk. Anything else is a jump.
		var can_walk: bool = is_next_step and figure in old and walker.to.distance_to(cell) < 1.5
		walker.from = walker.to if can_walk else cell
		walker.to = cell
		walker.progress = 0.0 if can_walk else 1.0
		if walker.to.x != walker.from.x:
			walker.faces_left = walker.to.x < walker.from.x
		_walkers[figure] = walker


## Godot calls this every frame. It moves the figures along.
func _process(delta: float) -> void:
	for walker: Walker in _walkers.values():
		if walker.progress < 1.0:
			walker.progress = minf(walker.progress + delta / WALK_SECONDS, 1.0)
			queue_redraw()


func _draw() -> void:
	if _town == null:
		return
	_draw_ground()
	for hole in _town.holes:
		_draw_art("hole", Vector2(hole.cell), 0.98)
	for cell in _town.rations:
		_draw_art("night_ration" if _is_rich(cell) else "ration", Vector2(cell), 0.55)
	for cell in _town.axe_boxes:
		_draw_art("axe_box", Vector2(cell), 0.85)
	for i in _town.survivors.size():
		var tint := Color.WHITE if i < _survivor_art.size() else REUSED_TINT
		_draw_survivor(_town.survivors[i], _survivor_art[i % _survivor_art.size()], tint)
	for i in _town.zombies.size():
		var zombie := _town.zombies[i]
		_draw_art(_zombie_art[i % _zombie_art.size()], _walkers[zombie].place(), FIGURE_SIZE, _walkers[zombie].faces_left)


func _draw_ground() -> void:
	var tint := NIGHT_TINT if _town.is_night() else DAY_TINT
	for y in _town.config.grid_size:
		for x in _town.config.grid_size:
			var cell := Vector2i(x, y)
			var area := Rect2(Vector2(cell) * _cell_size, Vector2.ONE * _cell_size)
			var shade := 1.0 if (x + y) % 2 == 0 else CHECKER_SHADE
			draw_texture_rect(_art["grass"], area, false, Color(tint * shade, 1.0))
			if show_sight and _is_in_sight(cell):
				draw_rect(area, SIGHT_COLOR)


func _is_in_sight(cell: Vector2i) -> bool:
	return _town.zombies.any(func(z: Zombie) -> bool:
		return Town.distance(z.cell, cell) <= _town.config.zombie_sight)


## Food that gives more energy than day food.
func _is_rich(cell: Vector2i) -> bool:
	return _town._energy_of_ration(cell) > _town.config.ration_energy


func _draw_survivor(survivor: Survivor, art_name: String, tint: Color) -> void:
	var walker: Walker = _walkers[survivor]
	if not survivor.is_alive:
		_draw_art("grave", walker.place(), 0.8)
		return
	_draw_art(art_name, walker.place(), 0.6 if survivor.is_hidden else FIGURE_SIZE, walker.faces_left, tint)
	if survivor.axe_swings > 0:
		var side := -1 if walker.faces_left else 1
		_draw_art("axe", walker.place() + Vector2(0.32 * side, 0.05), 0.55, walker.faces_left)
	if _town.config.starting_energy > 0:
		_draw_energy(survivor, walker.place())
	if survivor.has_stumbled:
		_draw_label(walker.place(), "oops!")


## Draws a picture in the middle of a cell. `size` is a fraction of the cell.
func _draw_art(art_name: String, place: Vector2, size: float, is_flipped := false,
		tint := Color.WHITE) -> void:
	var center := (place + Vector2.ONE / 2) * _cell_size
	var half := Vector2.ONE * _cell_size * size / 2
	draw_set_transform(center, 0.0, Vector2(-1 if is_flipped else 1, 1))
	draw_texture_rect(_art[art_name], Rect2(-half, half * 2), false, tint)
	draw_set_transform(Vector2.ZERO)


## A bar over the head. It is full at the energy a whole day and night takes.
func _draw_energy(survivor: Survivor, place: Vector2) -> void:
	var share := clampf(survivor.energy / _town.day_and_night_length(), 0.0, 1.0)
	var bar := Rect2((place + Vector2(0.15, 0.0)) * _cell_size, Vector2(0.7, 0.08) * _cell_size)
	draw_rect(bar, ENERGY_BACK)
	bar.size.x *= share
	draw_rect(bar, ENERGY_LOW.lerp(ENERGY_FULL, share))


func _draw_label(place: Vector2, text: String) -> void:
	var left := place * _cell_size + Vector2(0, _cell_size * 0.3)
	draw_string_outline(ThemeDB.fallback_font, left, text, HORIZONTAL_ALIGNMENT_CENTER, _cell_size, 18, 6, Color.BLACK)
	draw_string(ThemeDB.fallback_font, left, text, HORIZONTAL_ALIGNMENT_CENTER, _cell_size, 18)
