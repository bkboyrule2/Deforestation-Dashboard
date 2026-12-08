# Model Checkpoints

Trained model weights exceed GitHub's 100 MB standard Git file limit and are hosted as assets under **GitHub Releases** rather than committed directly to the repository.

Download the two best checkpoints from the project's GitHub Release and place them in this directory:

- `best_siamese_vit_b_16.pt` — Siamese ViT-Base/16 (Epoch 13, Test Global IoU: 27.79%)
- `best_siamese_resnet50.pt` — Siamese ResNet-50 (Epoch 24, Test Global IoU: 23.91%)

Once placed here, the Streamlit dashboard (`streamlit run src/app_bitemporal.py`) and evaluation scripts will load them automatically.
