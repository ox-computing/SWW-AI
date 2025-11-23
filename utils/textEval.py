# THIS FILE IS PART OF The Small World Web (SWW) PROJECT
#
# Copyright (c) 2024-2025 Alexander Jackson
# Copyright (c) Computing Infrastructure Lab, Department of Engineering Science, University of Oxford
#
# Use of this source code is governed by an MIT-style license that can be found in the LICENSE file or at https://opensource.org/licenses/MIT.

from textgen import bullet2text
from sentencesimilar import score_bullets
from matplotlib import pyplot as plt
import time
import numpy as np
import sys

# bullets_list = [
# [
# "Stray cat Whiskers roams.",
# "Shelters under oak tree.",
# "People leave food.",
# "Sunbathes in park."
# ],
# [
# "New electric car released.",
# "400-mile range.",
# "Self-driving enabled.",
# "Faster charging.",
# "Gov incentives available.",
# "Praised for design, efficiency."
# ],
# [
# "Scientist advances solar tech.",
# "Panel works in low light.",
# "Lowers electricity costs.",
# "Tested in various conditions.",
# "May accelerate clean energy.",
# "Gov, investors interested."
# ],
# [
# "Historic Scottish castle reopens.",
# "Dates to 12th century.",
# "Features halls, tunnels, gardens.",
# "Artifacts preserved.",
# "Tourists, historians excited."
# ],
# [
# "Space telescope launched.",
# "Studies exoplanets, galaxies.",
# "Uses advanced infrared tech.",
# "Aims to uncover universe origins.",
# "First images next month.",
# "Astronomers expect discoveries."
# ]
# ]
#List of lists of bullet points
bullets_list = [
[
[
"A bakery opens downtown.",
"Fresh bread and pastries daily.",
"Customers queue each morning.",
"Locally sourced ingredients used.",
"Owner personally greets visitors."
],
[
"New cycling trail in park.",
"Scenic forest and lake views.",
"Joggers and cyclists frequent it.",
"Benches and picnic spots available.",
"Wildlife sightings enhance experience."
],
[
"Saturday farmer’s market held.",
"Fresh produce and handmade goods.",
"Local artisans sell crafts.",
"Live music creates atmosphere.",
"Visitors sample organic products."
]
],
[
[
"A historic library reopens after restoration.",
"Rare books and manuscripts preserved.",
"Reading rooms feature antique furniture.",
"New digital archive provides global access.",
"Educational programs offered for visitors."
],
[
"A coastal town hosts an annual seafood festival.",
"Local fishermen showcase fresh catches.",
"Chefs prepare traditional and modern seafood dishes.",
"Music and performances entertain visitors.",
"Cooking workshops teach culinary techniques."
],
[
"A new wildlife sanctuary opens to protect endangered species.",
"Rescue efforts help injured and orphaned animals.",
"Guided tours educate visitors on conservation.",
"Volunteers assist with habitat restoration.",
"Research programs support biodiversity efforts."
]
],
[
[
"An old railway station is restored.",
"Historic architecture carefully preserved.",
"New museum exhibits railway history.",
"Vintage trains displayed for visitors.",
"Local businesses benefit from tourism.",
"Interactive tours engage school groups.",
"Renovation promotes cultural appreciation."
],
[
"A botanical garden expands with rare species.",
"New greenhouse features exotic plants.",
"Educational workshops teach gardening skills.",
"Pollinator habitats support bee conservation.",
"Visitors enjoy seasonal floral displays.",
"Research initiatives study plant adaptation.",
"Sustainability programs reduce water usage."
],
[
"An underwater research lab is built.",
"Scientists study marine ecosystems.",
"New discoveries aid ocean conservation.",
"Deep-sea species documented and analyzed.",
"Advanced robotics assist with exploration.",
"Public outreach raises environmental awareness.",
"Collaborations enhance global scientific efforts."
]
],
[
[
"A historic theater is renovated.",
"Restored interiors preserve original design.",
"New lighting and sound systems installed.",
"Classic and modern performances hosted.",
"Workshops offered for aspiring actors.",
"Local economy benefits from increased tourism.",
"Educational programs engage students.",
"Community events strengthen cultural ties."
],
[
"A national park expands its conservation efforts.",
"New wildlife corridors protect endangered species.",
"Eco-tourism initiatives boost funding.",
"Volunteers help maintain hiking trails.",
"Research programs study climate impact.",
"Sustainable practices reduce visitor footprint.",
"Educational centers teach environmental awareness.",
"Community involvement enhances preservation efforts."
],
[
"A deep-space telescope is launched.",
"Advanced sensors detect distant planets.",
"Infrared imaging reveals cosmic mysteries.",
"Global scientists analyze new data.",
"Public engagement in space discoveries increases.",
"AI processes vast amounts of images.",
"Findings could reshape astronomy theories.",
"International collaborations expand research potential."
]
],
[
[
"A historic castle undergoes extensive restoration.",
"Architects preserve medieval stonework.",
"New exhibits showcase artifacts and history.",
"Tour guides share stories of past rulers.",
"Renovated halls host cultural events.",
"Local businesses thrive from increased tourism.",
"Educational programs teach historical preservation.",
"A visitor center offers interactive displays.",
"New lighting enhances the castle’s grandeur.",
"Restoration efforts protect the site for future generations."
],
[
"A major marine conservation project launches.",
"Coral reef restoration efforts intensify.",
"Researchers study ocean biodiversity shifts.",
"Artificial reefs support marine life.",
"Fishing regulations protect fragile ecosystems.",
"Volunteer programs engage local communities.",
"Public campaigns raise environmental awareness.",
"Innovative technology monitors sea temperature.",
"Sustainable tourism guidelines are implemented.",
"Partnerships with governments expand global efforts."
],
[
"A futuristic city design is unveiled.",
"Renewable energy powers entire infrastructure.",
"Vertical gardens enhance urban greenery.",
"Automated transport reduces traffic congestion.",
"Smart homes adjust to environmental conditions.",
"AI manages resource distribution efficiently.",
"Public spaces foster community engagement.",
"Sustainability initiatives ensure long-term viability.",
"Advanced waste management reduces pollution.",
"The city sets a model for global urban development."
]
]
]

def warmup(model):
    _ = bullet2text({
        "n_words": 50,
        "bullets": [
            "A bakery opens downtown.",
            "Fresh bread and pastries daily.",
            "Customers queue each morning.",
            "Locally sourced ingredients used.",
            "Owner personally greets visitors."
        ]
    }, model)


bullets_list = [bullets_list[0]]


models = ["deepseek-r1:1.5b","deepseek-r1:8b","deepseek-r1:14b","llama3.2"]

# scores = [0,0,0,0]
# times = [0,0,0,0]
lengths = [[[],[],[],[],[]] , [[],[],[],[],[]] , [[],[],[],[],[]] , [[],[],[],[],[]]]
times = [[[],[],[],[],[]] , [[],[],[],[],[]] , [[],[],[],[],[]] , [[],[],[],[],[]]]
scores = [[[],[],[],[],[]] , [[],[],[],[],[]] , [[],[],[],[],[]] , [[],[],[],[],[]]]   

lengths = [[[]] , [[]] , [[]] , [[]]]
times = [[[]] , [[]] , [[]] , [[]]]
scores = [[[]] , [[]] , [[]] , [[]]]

n_words = [50,100,150,200,250]


# for i, model in enumerate(models):
#     print("Testing model: " + model)
#     warmup(model)
#     print("Finished Warmup!")
#     for j, bulletset in enumerate(bullets_list):
#         print("Testing bullet list: " + str(j+1) + " of " + str(len(bullets_list)))
#         target_length = n_words[j]
#         for k, bullets in enumerate(bulletset):
#             input = {"n_words": target_length, "bullets": bullets}
#             start = time.time()
#             output = bullet2text(input, model)
#             elapsed_time = time.time()-start
#             times[i][j].append(elapsed_time)
#             score = score_bullets(bullets, output, prop = 0.2, use_full = True)
#             scores[i][j].append(score)
#             lengths[i][j].append((len(output.split()) - target_length) * 100/ target_length)
#             if lengths[i][j][k] > 60:
#                 print("Aborted")
#                 sys.exit()
#             print("Model " + model + " scored: " + str(score))
#             print("Target Length: "+ str(target_length) + " Produced: " + str(len(output.split())))



    

# np.save("resources/sent_models_mac_full_50.npy", models)
# np.save("resources/sent_times_mac_full_50.npy", times)
# np.save("resources/sent_lengths_mac_full_50.npy", lengths)
# np.save("resources/sent_scores_mac_full_50.npy", scores)
# np.save("resources/target_length_mac_full_50.npy", n_words)

# models_mac = np.load("resources/sent_models_mac.npy")
# times_mac = np.load("resources/sent_times_mac.npy")
# lengths_mac = np.load("resources/sent_lengths_mac.npy")
# scores_mac = np.load("resources/sent_scores_mac.npy")
# n_words_mac = np.load("resources/target_length_mac.npy")

# models_cuda = np.load("resources/sent_models_cuda.npy")
# times_cuda = np.load("resources/sent_times_cuda.npy")
# lengths_cuda = np.load("resources/sent_lengths_cuda.npy")
# scores_cuda = np.load("resources/sent_scores_cuda.npy")
# n_words_cuda = np.load("resources/target_length_cuda.npy")

# sys.exit()
# Define consistent colors for models
model_colors = {
    "deepseek-r1:1.5b": "blue",
    "deepseek-r1:8b": "red",
    "deepseek-r1:14b": "green",
    "llama3.2": "orange",
    "qwq": "purple"
}  # Ensure colors are distinct and visually clear

# Load saved data
models_cuda = np.load("resources/sent_models_cuda_full.npy", allow_pickle=True)
scores_cuda = np.load("resources/sent_scores_cuda_full.npy", allow_pickle=True)
n_words_cuda = np.load("resources/target_length_cuda_full.npy", allow_pickle=True)
lengths_cuda = np.load("resources/sent_lengths_cuda_full.npy", allow_pickle=True)
times_cuda = np.load("resources/sent_times_cuda_full.npy", allow_pickle=True)

models_mac = np.load("resources/sent_models_mac_full.npy", allow_pickle=True)
scores_mac = np.load("resources/sent_scores_mac_full.npy", allow_pickle=True)
n_words_mac = np.load("resources/target_length_mac_full.npy", allow_pickle=True)
lengths_mac = np.load("resources/sent_lengths_mac_full.npy", allow_pickle=True)
times_mac = np.load("resources/sent_times_mac_full.npy", allow_pickle=True)

# Convert scores to NumPy arrays for easier computation
scores_cuda = np.array(scores_cuda, dtype=object)
lengths_cuda = np.array(lengths_cuda, dtype=object)
times_cuda = np.array(times_cuda, dtype=object)
scores_mac = np.array(scores_mac, dtype=object)
lengths_mac = np.array(lengths_mac, dtype=object)
times_mac = np.array(times_mac, dtype=object)

# Compute means and standard deviations for each model
mean_scores_cuda = np.array([[np.mean(s) for s in model_scores] for model_scores in scores_cuda])
std_scores_cuda = np.array([[np.std(s) for s in model_scores] for model_scores in scores_cuda])
mean_times_cuda = np.array([[np.mean(t) for t in model_times] for model_times in times_cuda])
std_times_cuda = np.array([[np.std(t) for t in model_times] for model_times in times_cuda])
mean_lengths_cuda = np.array([[np.mean(l) for l in model_lengths] for model_lengths in lengths_cuda])
std_lengths_cuda = np.array([[np.std(l) for l in model_lengths] for model_lengths in lengths_cuda])

mean_scores_mac = np.array([[np.mean(s) for s in model_scores] for model_scores in scores_mac])
std_scores_mac = np.array([[np.std(s) for s in model_scores] for model_scores in scores_mac])
mean_times_mac = np.array([[np.mean(t) for t in model_times] for model_times in times_mac])
std_times_mac = np.array([[np.std(t) for t in model_times] for model_times in times_mac])
mean_lengths_mac = np.array([[np.mean(l) for l in model_lengths] for model_lengths in lengths_mac])
std_lengths_mac = np.array([[np.std(l) for l in model_lengths] for model_lengths in lengths_mac])





# Create subplots
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

# **Subplot 1: Box Plot for Sentence BERT Score per Model**

# Define models in the correct alternating order (Mac → CUDA)
sorted_models = []
sorted_scores_cleaned = []  # Store only valid lists

models_new = ["r1:1.5b", "r1:8b", "r1:14b", "llama3.2"]

for i, model in enumerate(models_new):
    sorted_models.append(model)  # Mac version first
    sorted_models.append(model)  # CUDA version second

    # Flatten all SBERT scores across all n_words and bullet sets
    all_scores_mac = [score for sublist in scores_mac[i] for score in sublist if score is not None]
    all_scores_cuda = [score for sublist in scores_cuda[i] for score in sublist if score is not None]

    # Ensure non-empty lists (boxplot fails on empty lists)
    if not all_scores_mac:
        all_scores_mac = [np.nan]  # Placeholder for empty cases
    if not all_scores_cuda:
        all_scores_cuda = [np.nan]

    sorted_scores_cleaned.append(all_scores_mac)  # Append Mac version scores
    sorted_scores_cleaned.append(all_scores_cuda)  # Append CUDA version scores

# Define alternating colors: Mac (MPS) = blue, CUDA = red
mac_color = "royalblue"
cuda_color = "darkred"
colors = [mac_color if i % 2 == 0 else cuda_color for i in range(len(sorted_models))]

# Create Box Plot
box = axes[0].boxplot(sorted_scores_cleaned, tick_labels=sorted_models, patch_artist=True)

# Apply alternating colors to boxes
for patch, color in zip(box["boxes"], colors):
    patch.set_facecolor(color)

# Labels and title
axes[0].set_xlabel("Models")
axes[0].set_ylabel("Sentence BERT Score")
axes[0].set_title("Box Plot of Sentence BERT Score per Model")

# Grid for better readability
axes[0].grid(True)

# Add legend manually
handles = [
    plt.Line2D([0], [0], color=mac_color, lw=4, label="M1 Pro with MPS"),
    plt.Line2D([0], [0], color=cuda_color, lw=4, label="NVIDIA RTX 4000 Ada")
]
axes[0].legend(handles=handles, loc="upper left")





# **Subplot 2: Box Plot for Length Deviation per Model**

# Ensure models are in the correct alternating order: Mac → CUDA
sorted_models = []
sorted_lengths_cleaned = []

models_new = ["r1:1.5b", "r1:8b", "r1:14b", "llama3.2"]

for i, model in enumerate(models_new):  # Loop through models
    sorted_models.append(model)  # Mac version first
    sorted_models.append(model)  # CUDA version second

    # Flatten all length deviation values across all n_words and bullet sets
    all_lengths_mac = [length for sublist in lengths_mac[i] for length in sublist if length is not None]
    all_lengths_cuda = [length for sublist in lengths_cuda[i] for length in sublist if length is not None]

    # Ensure non-empty lists (boxplot fails on empty lists)
    if not all_lengths_mac:
        all_lengths_mac = [np.nan]  # Placeholder for empty cases
    if not all_lengths_cuda:
        all_lengths_cuda = [np.nan]

    sorted_lengths_cleaned.append(all_lengths_mac)  # Append Mac version lengths
    sorted_lengths_cleaned.append(all_lengths_cuda)  # Append CUDA version lengths



# Define alternating colors: Mac (MPS) = blue, CUDA = red
mac_color = "royalblue"
cuda_color = "darkred"

# Assign colors alternately (Mac first, then CUDA)
colors = [mac_color if i % 2 == 0 else cuda_color for i in range(len(sorted_models))]

# Create Box Plot
box = axes[1].boxplot(sorted_lengths_cleaned, tick_labels=sorted_models, patch_artist=True)

# Apply alternating colors to boxes
for patch, color in zip(box["boxes"], colors):
    patch.set_facecolor(color)

# Labels and title
axes[1].set_xlabel("Models")
axes[1].set_ylabel("Length Deviation (%)")
axes[1].set_title("Box Plot of Length Deviation per Model")

# Grid for better readability
axes[1].grid(True)

# Add legend manually
handles = [
    plt.Line2D([0], [0], color=mac_color, lw=4, label="M1 Pro with MPS"),
    plt.Line2D([0], [0], color=cuda_color, lw=4, label="NVIDIA RTX 4000 Ada")
]
axes[1].legend(handles=handles, loc="upper left")

# **Subplot 3: Time Taken vs Number of Words**
for i, model in enumerate(models_mac):
    color = model_colors.get(model, "black")
    axes[2].plot(n_words, mean_times_mac[i], marker='o', linestyle='-', color=color, label=f"{model} - M1 Pro with MPS")
for i, model in enumerate(models_cuda):
    color = model_colors.get(model, "black")  # Default to black if not found
    axes[2].plot(n_words, mean_times_cuda[i], marker='o', linestyle='--', color=color, label=f"{model} - NVIDIA RTX 4000 Ada")

axes[2].set_xlabel('Number of Words')
axes[2].set_ylabel('Time Taken (s)')
axes[2].set_title('Time Taken vs Number of Words')
axes[2].legend()
axes[2].grid(True)

# Adjust layout
plt.tight_layout()

# Show the figure
plt.show()