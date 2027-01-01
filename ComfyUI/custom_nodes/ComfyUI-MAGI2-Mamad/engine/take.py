"""What the clip takes from each reference: a choice in 'MAGI-2 Home References' writes the line that the model needs at the start of every prompt."""
AS_WRITTEN = "as written"
LINES = {
    "camera, cuts and movement": "a rough 3D scene. Follow its camera, its framing, every cut at the same moment, and where everybody stands and how they move. "
                                 "Leave out its look: its grey shapes stand for real people, things and places.",
    "camera and cuts": "the camera. Follow its framing, its camera movement and every cut at the same moment. Leave out its people, its things and its look.",
    "movement": "the movement. Follow how the body moves, and when. Leave out the person, the clothes and the background.",
    "person": "a person. Keep the face, the hair and the clothes. Leave out the pose and the background.",
    "clothes": "the clothes. Keep their cut, their colours and their material. Leave out the person and the background.",
    "thing": "a thing. Keep its shape, its colours and its material. Leave out the hands and the background.",
    "place": "the place. Keep the room or the landscape, what stands in it and the light. Leave out any people.",
    "look": "the look. Keep its style, its colours and its light. Leave out its people, its things and its place.",
    "voice": "a voice. Keep its sound, its pitch and its accent. Leave out its words.",
}
CHOICES = AS_WRITTEN, *LINES


def lines(bundle):
    """One line for each reference with a choice, with the names that the user sees."""
    return [f"ref_{number}: {LINES[group.take]}" for number, group in zip(bundle.numbers(), bundle.groups) if group.take in LINES]


def written(prompt, bundle):
    """The prompt with these lines before it. An empty one stays empty: usually a negative prompt."""
    more = lines(bundle)
    if not more or not prompt.strip():
        return prompt
    return "\n".join(more) + "\n\n" + prompt
