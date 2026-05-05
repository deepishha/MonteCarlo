import os
import certifi
import nltk
import numpy as np
import string
import random
import matplotlib.pyplot as plt
from nltk.corpus import brown

# --- 1. SYSTEM & CORPUS SETUP ---
os.environ['SSL_CERT_FILE'] = certifi.where()

def get_bigram_matrix():
    """Generates the English linguistic baseline from the Brown Corpus."""
    try:
        nltk.data.find('corpora/brown')
    except LookupError:
        nltk.download('brown')

    alphabet = string.ascii_uppercase
    matrix = np.ones((26, 26))  # Laplace Smoothing
    words = brown.words()

    for word in words:
        word = word.upper()
        clean = "".join([c for c in word if c in alphabet])
        for i in range(len(clean) - 1):
            try:
                idx1, idx2 = alphabet.index(clean[i]), alphabet.index(clean[i + 1])
                matrix[idx1, idx2] += 1
            except ValueError:
                continue

    row_sums = matrix.sum(axis=1, keepdims=True)
    return np.log(matrix / row_sums)


# --- 2. THE ADAPTIVE ENGINE ---

def get_fitness(text, key_map, matrix):
    """Calculates log-likelihood fitness."""
    decrypted = "".join([key_map.get(c, c) for c in text.upper()])
    score = 0.0
    for i in range(len(decrypted) - 1):
        c1, c2 = decrypted[i], decrypted[i + 1]
        if c1 in string.ascii_uppercase and c2 in string.ascii_uppercase:
            idx1, idx2 = ord(c1) - 65, ord(c2) - 65
            score += matrix[idx1, idx2]
    return score


def calculate_accuracy(original, recovered):
    """Calculates character-level decryption success percentage."""
    matches = sum(1 for o, r in zip(original.upper(), recovered.upper())
                  if o in string.ascii_uppercase and o == r)
    total = sum(1 for o in original.upper() if o in string.ascii_uppercase)
    return (matches / total) * 100 if total > 0 else 0


def run_pure_mcmc(ciphertext, plaintext, matrix, iterations=5000000, fixed_sigma=3.0):
    """
    Pure MCMC (Metropolis-Hastings) without Simulated Annealing or Reheating.
    """
    alphabet = list(string.ascii_uppercase)
    curr_key_list = alphabet[:]
    random.shuffle(curr_key_list)

    curr_key = dict(zip(alphabet, curr_key_list))
    curr_score = get_fitness(ciphertext, curr_key, matrix)

    # Trackers
    scores, accuracies = [], []

    print(f"Starting Pure MCMC with fixed Sigma = {fixed_sigma}...")

    for i in range(iterations):
        # 1. Propose Swap (State Transition)
        idx1, idx2 = random.sample(range(26), 2)
        prop_list = curr_key_list[:]
        prop_list[idx1], prop_list[idx2] = prop_list[idx2], prop_list[idx1]
        prop_key = dict(zip(alphabet, prop_list))
        prop_score = get_fitness(ciphertext, prop_key, matrix)

        # 2. Acceptance Logic (Metropolis-Hastings at constant temperature)
        if prop_score > curr_score:
            curr_key_list, curr_key, curr_score = prop_list, prop_key, prop_score
        else:
            # Acceptance probability is now static because sigma never changes
            if random.random() < np.exp((prop_score - curr_score) / fixed_sigma):
                curr_key_list, curr_key, curr_score = prop_list, prop_key, prop_score

        # 3. Logging (No cooling or reheating occurs here)
        if i % 500 == 0:
            scores.append(curr_score)
            current_decryption = "".join([curr_key.get(c, c) for c in ciphertext])
            accuracies.append(calculate_accuracy(plaintext, current_decryption))

    return curr_key, scores, accuracies
# --- 3. EXECUTION & VISUALIZATION ---

def main():
    matrix = get_bigram_matrix()

    # Complex MDS-related text to test convergence
    # plaintext = """
    # MARKOV CHAIN MONTE CARLO METHODS ARE ESSENTIAL FOR BAYESIAN INFERENCE IN HIGH DIMENSIONAL
    # SPACES WHERE TRADITIONAL OPTIMIZATION FAILS. BY USING THE METROPOLIS HASTINGS ALGORITHM,
    # WE CAN EXPLORE THE POSTERIOR DISTRIBUTION OF A SUBSTITUTION CIPHER KEY.
    # """
    plaintext = """
    DATA SCIENCE REQUIRES A DEEP UNDERSTANDING OF STATISTICAL METHODS. 
    MARKOV CHAIN MONTE CARLO IS A POWERFUL TECHNIQUE FOR SAMPLING FROM 
    COMPLEX DISTRIBUTIONS WHERE ANALYTICAL SOLUTIONS ARE IMPOSSIBLE.
    """
    # Substitution cipher generation stage
    alphabet = list(string.ascii_uppercase)
    shuffled = alphabet[:]
    random.shuffle(shuffled)
    true_key = dict(zip(alphabet, shuffled))
    cipher = "".join([true_key.get(c, c) for c in plaintext.upper()])

    # Run Engine
    best_key, s_trace, a_trace = run_pure_mcmc(cipher, plaintext, matrix)

    # Final Output
    final_text = "".join([best_key.get(c, c) for c in cipher])
    print(f"\nFinal Decrypted Text:\n{final_text}")
    print(f"Final Accuracy: {a_trace[-1]:.2f}%")

    # Plot Convergence
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))
    ax1.plot(s_trace, color='blue', label='Log-Likelihood')
    ax1.set_title("Fitness Score Trace (Convergence)")
    ax2.plot(a_trace, color='green', label='Accuracy')
    ax2.set_title("Character Accuracy % Over Time")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()