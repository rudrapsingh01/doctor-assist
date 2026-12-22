import spacy
from spacy.training import Example
from spacy.util import minibatch, compounding
import random
import os

# Sample training data for medical reports (add more real data for better results)
TRAIN_DATA = [
    ("Patient Hb: 12.5, normal range 12-16. Glucose: 90, normal.", {"entities": [(9, 13, "PARAMETER"), (15, 19, "VALUE"), (42, 49, "PARAMETER"), (51, 53, "VALUE")]}),
    ("CBC report: WBC 8.5, abnormal. Platelets 200, normal.", {"entities": [(12, 15, "PARAMETER"), (16, 19, "VALUE"), (32, 41, "PARAMETER"), (42, 45, "VALUE")]}),
    ("LFT: ALT 45, high. AST 30, normal.", {"entities": [(5, 8, "PARAMETER"), (9, 11, "VALUE"), (20, 23, "PARAMETER"), (24, 26, "VALUE")]}),
    # Add more examples here, e.g., from real reports
]

def train_model(train_data, model_name="ai_models/nlp_model", n_iter=100):
    # Load base model or create blank
    if os.path.exists(model_name):
        nlp = spacy.load(model_name)
        print("Loaded existing model for fine-tuning.")
    else:
        nlp = spacy.blank("en")  # Create blank model
        print("Creating new blank model.")

    # Add NER pipeline if not present
    if "ner" not in nlp.pipe_names:
        ner = nlp.add_pipe("ner")
    else:
        ner = nlp.get_pipe("ner")

    # Add labels
    for _, annotations in train_data:
        for ent in annotations.get("entities"):
            ner.add_label(ent[2])

    # Disable other pipes during training
    other_pipes = [pipe for pipe in nlp.pipe_names if pipe != "ner"]
    with nlp.disable_pipes(*other_pipes):
        optimizer = nlp.begin_training()
        for itn in range(n_iter):
            random.shuffle(train_data)
            losses = {}
            batches = minibatch(train_data, size=compounding(4.0, 32.0, 1.001))
            for batch in batches:
                examples = []
                for text, annotations in batch:
                    examples.append(Example.from_dict(nlp.make_doc(text), annotations))
                nlp.update(examples, drop=0.5, losses=losses)
            print(f"Iteration {itn + 1}, Losses: {losses}")

    # Save the model
    os.makedirs(os.path.dirname(model_name), exist_ok=True)
    nlp.to_disk(model_name)
    print(f"Model saved to {model_name}")

if __name__ == "__main__":
    train_model(TRAIN_DATA)