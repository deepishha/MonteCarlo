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


def run_adaptive_mcmc(ciphertext, plaintext, matrix, iterations=1000000):
    """
    Prevents Local Maxima using Simulated Annealing + Periodic Reheating.
    """
    alphabet = list(string.ascii_uppercase) # domain for my cipher
    # initial guess at the decryption key
    curr_key_list = alphabet[:]
    random.shuffle(curr_key_list)
    # zips the original alphabet with the shuffled list to create dictionary mapping A:X B:Z
    #this is the state that sampler will attempt to improve in every iteration
    curr_key = dict(zip(alphabet, curr_key_list))
    # calculates log-likelihood of the current key by comparing the bigram frequencies of the resulting decrypted text against the brown corpus baseline

    curr_score = get_fitness(ciphertext, curr_key, matrix)

    # Trackers
    scores, accuracies = [], []
    best_score_window = curr_score

    # Thermal Parameters
    sigma = 2.0  # Initial "Liquid" Sigma
    cooling_rate = 0.99999

    print(f"[4/5] Starting Decryption with Adaptive Reheating...")

    for i in range(iterations):
        # 1. Propose Swap
        idx1, idx2 = random.sample(range(26), 2)
        prop_list = curr_key_list[:]
        prop_list[idx1], prop_list[idx2] = prop_list[idx2], prop_list[idx1]
        prop_key = dict(zip(alphabet, prop_list))
        prop_score = get_fitness(ciphertext, prop_key, matrix)

        # 2. Acceptance (Metropolis-Hastings)
        if prop_score > curr_score:
            curr_key_list, curr_key, curr_score = prop_list, prop_key, prop_score
        else:
            # Acceptance probability increases with higher sigma
            if random.random() < np.exp((prop_score - curr_score) / sigma):
                curr_key_list, curr_key, curr_score = prop_list, prop_key, prop_score

        # 3. REHEATING LOGIC: Detect Local Maxima
        if i % 200000 == 0 and i > 0:
            if curr_score <= best_score_window: # checks if the current fitness score is worse than or equal to the score recorded at the last checkpoint. If the score hasn't improved despite thousands of attempts, the model is likely trapped in a Local Maximum
                sigma = 3.0  # Reset to "Molten" to escape trap
                print(f"   [Reheat] Iteration {i}: Local Maximum detected. Increasing Sigma.")
            best_score_window = curr_score

        # 4. Cooling
        #simulated annealing step.
        sigma *= cooling_rate # the temperature of sigma value drops slowly.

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
    best_key, s_trace, a_trace = run_adaptive_mcmc(cipher, plaintext, matrix)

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