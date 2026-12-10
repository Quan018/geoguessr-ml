# Showcase guide

## Thirty-second introduction

“I built a model that predicts which country a street scene is in. It uses a pretrained CLIP image encoder, which I adapted with a country classifier and partial fine-tuning. It supports 96 countries and territories. The browser companion captures the street image, gets the prediction from the model running locally, and places and submits its guess. The latest version combines that classifier with the published StreetCLIP geolocation model. On the development validation set, the combination gets the country right about 68% of the time, or about 87% in its top three. These are development results; upstream pretraining overlap is unknown.”

## Visitor flow

1. Keep Rex and the local model service running. Open a fresh OpenGuessr street round in Search and keep it foregrounded.
2. Invite the visitor to make a country prediction before revealing the model's output.
3. Press **Play one round** to capture, predict, place the country anchor, and submit. Open **Captured street views** to show the actual model input.
4. Compare the revealed country with both predictions. Explain that country recognition and map distance are different measurements.
5. Press the game's Continue control for another visitor. Use **Stop** before changing tabs or modes.

The single-laptop country challenge is the fallback. For head-to-head play, OpenGuessr’s Multiplayer → Host flow was rehearsed with two independent browser seats over three shared rounds. The AI submitted and waited for host advancement. Both real laptops must join the same room at the showcase. GeoGuessr private-group play remains unverified. Avoid comparing scores from unrelated random rounds.

## Controls

- **Play one round:** predicts, places the country anchor, and submits once.
- **Predict:** shows model output without placing a pin. Useful when a visitor should still have time to choose.
- **Start five rounds:** bounded to five submissions. In a shared game, leave practice advancement off so the host controls transitions.
- **Tools and settings:** optional camera comparison, four-view play, singleplayer advancement, and log export.
- **Stop:** cancels further work. An already submitted guess cannot be undone.

Single-view is the default. Four-view mode is an interesting demonstration of gathering more visual evidence, but the small live pilot does not prove that it is better. It also takes longer. Use **Compare camera views** to demonstrate rotation without submitting a guess.

## Questions visitors may ask

**Did you train the entire model from scratch?**

No. CLIP supplies pretrained visual features. The country classifier was trained for this task, then the last vision block, final normalization, and projection were adapted with small updates. Earlier vision layers stay frozen. The latest showcase combines that project model with the published StreetCLIP specialist using fixed equal weights. The specialist itself was not trained by this project.

**What data did you use?**

Street-level images from Josef Bednar's World StreetView 500k dataset. The current model uses 14,247 training images and 1,098 validation images. Another 1,104 images remain reserved for independent testing. Geographic separation, panorama deduplication, and image checks reduce overlap between splits.

**Why only 96 countries?**

Those labels passed the project's data-availability and geographic split requirements. Coverage is limited by the source dataset and sampling. The classifier must choose among supported labels, even for a scene from an unsupported country.

**Does 90% mean it is almost certain?**

No. The displayed percentages are softmax model scores. High scores can accompany wrong guesses; they have not been calibrated as real-world confidence.

**Why can it identify the country but miss the city?**

The model predicts a country. A representative training location supplies the map pin. Precise coordinates are a separate future modeling problem.

**What improved, and what did not?**

Frozen CLIP reached 58.7% first-guess validation accuracy across 96 labels. Small-update partial fine-tuning reached 59.4%. Crop augmentation improved average country recall to 60.5% but reduced overall accuracy to 58.6%. Combining the project classifier with published StreetCLIP then reached 68.1% first guess and 87.4% top three. The members make different errors; averaging their country distributions corrected more mistakes than it introduced. These are development results, not independent test results. StreetCLIP pretraining imagery is unreleased, so upstream validation overlap is unknown.

## Recovery

- Blank or unusual input: inspect **Captured street views**. The dark-frame guard retries up to five captures and stops if they remain blank. Wait for the scene to load, then retry once.
- Layout or round changed: press **Stop**, let the layout settle, and start a fresh attempt.
- Local model unavailable: return to Rex. From the project venv run `python predict.py --encoder fusion --companion --no-open`. Keep that process running. Use `--encoder finetuned` to restore the original project-only model.
- Companion unavailable: use the manual image-upload interface at `http://127.0.0.1:8765`. Pairing tokens are private; do not show the terminal token in a public screen share.
- Shared game unavailable: use the single-laptop country challenge above.

Project: https://github.com/Quan018/geoguessr-ml
