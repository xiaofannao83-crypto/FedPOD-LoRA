# FedPOD-LoRA

conda create -n fedpod-lora python=3.10
conda activate fedpod-lora
conda install pytorch==2.1.0 torchvision==0.16.0 torchaudio==2.1.0 pytorch-cuda=12.1 -c pytorch -c nvidia
pip install -e .[llm]


## Training

Now, we can fine-tune a LLM with FedPOD-LoRA:


python federatedscope/main.py --cfg federatedscope/glue/yamls/fedpod-lora.yaml

conda activate fedpod-lora
source activate fedpod-lora

python federatedscope/main.py --cfg federatedscope/glue/yamls/fedpod-lora-mnli.yaml













