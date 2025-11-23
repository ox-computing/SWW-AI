# THIS FILE IS PART OF The Small World Web (SWW) PROJECT
#
# Copyright (c) 2024-2025 Alexander Jackson
# Copyright (c) Computing Infrastructure Lab, Department of Engineering Science, University of Oxford
#
# Use of this source code is governed by an MIT-style license that can be found in the LICENSE file or at https://opensource.org/licenses/MIT.
# Each list is a site with the first entry being Small imgs, second Medium imgs, Third Large imgs, and Fourth the number of text blocks

sites = [
    [4,2,1,10],
    [3,4,5,3],
    [8,1,0,8],
    [2,2,7,3],
    [2,1,0,15],
    [1,0,0,0],
    [0,1,0,0],
    [0,0,1,0],
    [0,0,0,1],
]
# Each entry is the size of the small, medium, large images and the number of text blocks traditionally

size_trad = [8192,32768,131072,1250]

# Each entry is the size of the small, medium, large images and the number of text blocks in the meta data
size_meta = [428,428,428,649]

c = 8.7*10**-6
cupper = 1.5*c
clower = 0.5*c
# c = 10**-7

n_hops = 10

gen_serv = [137.5, 212.5, 775, 1500]
gen_client = [73.5,199.5,3255,47]

def calc_energy(sites, size_trad, size_meta, n_hops, c):
    """
    Calculate the energy of a site.
    """
    for site in sites:
        energy = []
        # Calculate the energy of the site
        # Scenario 1 - Just send from the server to client no generation
        energy.append( (site[0] * size_trad[0] + site[1] * size_trad[1] + site[2] * size_trad[2] + site[3] * size_trad[3]) * c * n_hops)
        # Scenario 2 - Just send from the server to client with generation on server
        energy.append( (site[0] * size_trad[0] + site[1] * size_trad[1] + site[2] * size_trad[2] + site[3] * size_trad[3]) * c * n_hops + (site[0] * gen_serv[0] + site[1] * gen_serv[1] + site[2] * gen_serv[2] + site[3] * gen_serv[3]))
        # Scenario 3 - Generate medium and large on server and send to client. Send metadata of small and text block to client and generate there
        energy.append( (site[0] * size_meta[0] + site[1] * size_trad[1] + site[2] * size_trad[2] + site[3] * size_meta[3]) * c * n_hops + (site[0] * gen_client[0] + site[1] * gen_serv[1] + site[2] * gen_serv[2] + site[3] * gen_client[3]))
        # Scenario 4 - Generate only large on the server and send to client. Send metadata of small and medium and text block to client and generate there
        energy.append( (site[0] * size_meta[0] + site[1] * size_meta[1] + site[2] * size_trad[2] + site[3] * size_meta[3]) * c * n_hops + (site[0] * gen_client[0] + site[1] * gen_client[1] + site[2] * gen_serv[2] + site[3] * gen_client[3]))
        # Scenario 5 - Send all metadata to client and generate everything there
        energy.append( (site[0] * size_meta[0] + site[1] * size_meta[1] + site[2] * size_meta[2] + site[3] * size_meta[3]) * c * n_hops + (site[0] * gen_client[0] + site[1] * gen_client[1] + site[2] * gen_client[2] + site[3] * gen_client[3]))

        # print("Energy: ")
        # print(energy)
        print("Energy Factor: ")
        print(find_ratio(energy))
        

def find_ratio(energy):
    # Find ratio of scenario i to scenario 1
    ratio = []
    for i in range(1, len(energy)):
        ratio.append(energy[i] / energy[0])
    return ratio
print("CLOWER")
calc_energy(sites, size_trad, size_meta, n_hops, clower)
print("CUPPER")
calc_energy(sites, size_trad, size_meta, n_hops, cupper)
