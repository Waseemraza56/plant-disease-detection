from src.predict import SURE_LIMIT

EMOJI = {
    "Apple": "🍎", "Bell pepper": "🫑", "Blueberry": "🫐", "Cherry": "🍒", "Corn": "🌽",
    "Grape": "🍇", "Orange": "🍊", "Peach": "🍑", "Potato": "🥔", "Squash": "🎃",
    "Strawberry": "🍓", "Tomato": "🍅",
}


def with_emoji(plant):
    return f"{EMOJI.get(plant, '🌿')} {plant}"


def hero():
    return """
    <div class="hero">
      <span class="leaf">🍃</span><span class="leaf">🍂</span><span class="leaf">🌿</span><span class="leaf">🍁</span>
      <h1>Leaf Doctor</h1>
      <p>Show it a leaf. It names the plant and the disease, and tells you when it is not sure.</p>
      <div class="chips">
        <div class="chip"><b>14</b>plants</div>
        <div class="chip"><b>38</b>leaf conditions</div>
        <div class="chip"><b>92%</b>right answer in top 3 (field photos)</div>
      </div>
    </div>"""


def pick_message(best):
    if best["share"] < SURE_LIMIT:
        return "unsure", "Not sure", "Try a clear, close photo of one leaf in good light."
    if best["disease"] == "healthy":
        return "healthy", "Looks healthy", "No disease found. Keep checking new leaves now and then."
    return "sick", best["disease"], "Keep this plant apart from healthy ones and ask a local expert about treatment."


def result_card(guesses):
    best = guesses[0]
    kind, title, tip = pick_message(best)
    plant = "Best guess is below" if kind == "unsure" else with_emoji(best["plant"])

    bars = ""
    for guess in guesses:
        share = guess["share"] * 100
        bars += f"""
        <div class="guess">
          <div><span>{with_emoji(guess['plant'])}: {guess['disease']}</span><b>{share:.0f}%</b></div>
          <div class="bar"><span style="width: {share:.1f}%"></span></div>
        </div>"""

    return f"""
    <div class="card {kind}">
      <div class="top">
        <div class="ring" style="--share: {best['share']:.0%}">{best['share']:.0%}</div>
        <div><div class="plant">{plant}</div><div class="name">{title}</div></div>
      </div>
      {bars}
      <div class="tip">💡 {tip}</div>
    </div>"""


def steps():
    return """
    <div class="steps">
      <div class="step"><i>📸</i><b>1. Add a leaf</b>Pick a sample, upload a photo or use the camera.</div>
      <div class="step"><i>🔍</i><b>2. It looks closely</b>A neural network compares it with 38 leaf conditions.</div>
      <div class="step"><i>🩺</i><b>3. See the result</b>You get its top 3 guesses and how sure it is.</div>
    </div>"""
