import numpy as np
from collections import deque
import random
import gymnasium
import minigrid
import matplotlib.pyplot as plt

class NGCCircuit:
    """NGC circuit: Hebbian outer-product then Adam-on-Hebbian with scaling/clipping for stability."""
    def __init__(self, input_dim, output_dim, hidden_layers=[512,256], learning_rate=5e-4):
        self.layers = [output_dim] + hidden_layers + [input_dim]
        self.num_layers = len(self.layers)

        self.learning_rate = learning_rate
        self.beta = 0.1
        self.gamma = 0.01
        self.gamma_e = 0.8
        self.K = 10

        self.W = {}
        self.b = {}
        for l in range(self.num_layers - 1):
            fan_in = int(self.layers[l+1])
            self.W[l+1] = np.random.randn(self.layers[l], fan_in) * np.sqrt(2.0 / max(1, fan_in))
            self.b[l] = np.zeros(self.layers[l])

        self.E = {l: self.W[l].T.copy() for l in self.W.keys()}

        self.MW = {l: np.ones_like(self.W[l]) for l in self.W.keys()}
        self.ME = {l: np.ones_like(self.W[l].T) for l in self.W.keys()}

        # Adam state
        self.beta1 = 0.9
        self.beta2 = 0.999
        self.epsilon = 1e-8
        self.t = 0
        self.m_W = {l: np.zeros_like(self.W[l]) for l in self.W.keys()}
        self.v_W = {l: np.zeros_like(self.W[l]) for l in self.W.keys()}
        
        # per-update clipping and small decay to stabilize learning
        self.max_update = 1e-2       # clip per-element Adam step to this magnitude
        self.weight_decay = 1e-5     # multiplicative decay applied after update

        # scale for Hebbian delta (tunable, set small for motor circuits)
        self.hebb_scale = 1.0

        # neural state
        self.z = {l: np.zeros(self.layers[l]) for l in range(self.num_layers)}
        self.z_bar = {l: np.zeros(self.layers[l]) for l in range(self.num_layers-1)}
        self.e = {l: np.zeros(self.layers[l]) for l in range(self.num_layers-1)}

    def phi(self, x):
        return np.maximum(0, x)

    def g(self, x):
        return x

    def settle(self, x_input, x_output):
        x_input = np.array(x_input, dtype=np.float32)
        x_output = np.array(x_output, dtype=np.float32)
        self.z[self.num_layers-1] = x_input.copy()
        self.z[0] = x_output.copy()

        for step in range(self.K):
            for l in range(self.num_layers-1):
                pred = self.W[l+1] @ self.phi(self.z[l+1]) + self.b[l]
                self.z_bar[l] = self.g(pred)
            for l in range(self.num_layers-1):
                self.e[l] = self.z[l] - self.z_bar[l]
            for l in range(1, self.num_layers-1):
                error_feedback = self.E[l] @ self.e[l-1] if l > 0 else 0
                dphi_dz = (self.z[l] > 0).astype(np.float32)
                update = -self.gamma * self.z[l] - self.e[l] + error_feedback * dphi_dz
                self.z[l] += self.beta * np.clip(update, -1.0, 1.0)

    def ancestral_projection(self, x_input):
        x_input = np.array(x_input, dtype=np.float32)
        z_proj = {}
        z_proj[self.num_layers-1] = x_input.copy()
        for l in range(self.num_layers-2, -1, -1):
            z_proj[l] = self.g(self.W[l+1] @ self.phi(z_proj[l+1]) + self.b[l])
        return z_proj[0]

    def update_weights(self):
        # Adam-on-Hebbian with scaled Hebbian delta and clipping guards
        self.t += 1
        for l in range(self.num_layers - 1):
            phi_next = self.phi(self.z[l+1])
            delta_w_hebb = np.outer(self.e[l], phi_next)

            # scale the Hebbian delta (important for stability)
            scaled_delta = self.hebb_scale * delta_w_hebb

            grad = -scaled_delta

            self.m_W[l+1] = self.beta1 * self.m_W[l+1] + (1 - self.beta1) * grad
            self.v_W[l+1] = self.beta2 * self.v_W[l+1] + (1 - self.beta2) * (grad ** 2)

            m_hat = self.m_W[l+1] / (1 - self.beta1 ** self.t)
            v_hat = self.v_W[l+1] / (1 - self.beta2 ** self.t)

            # guard against transients
            m_hat = np.clip(m_hat, -5.0, 5.0)
            v_hat = np.clip(v_hat, 1e-8, 1e8)

            # compute Adam step (delta), clip per-element then apply
            delta = self.learning_rate * m_hat / (np.sqrt(v_hat) + self.epsilon)
            delta = np.clip(delta, -self.max_update, self.max_update)

            self.W[l+1] -= delta

            # small multiplicative weight decay for stability
            self.W[l+1] *= (1.0 - self.weight_decay)

            # weight clipping for safety
            self.W[l+1] = np.clip(self.W[l+1], -5.0, 5.0)

            # update error-feedback weights using scaled delta
            delta_E = self.gamma_e * (scaled_delta.T * self.ME[l+1])
            self.E[l+1] += delta_E
            self.E[l+1] = np.clip(self.E[l+1], -5.0, 5.0)


class MINERVA2:
    def __init__(self, capacity=1000000, power=3, window_length=10, use_discrepancy=True):
        """
        MINERVA2 memory store / retrieve.

        power: exponent applied to cosine similarities during retrieval (paper uses 3).
        use_discrepancy: if True, store residuals (observed - retrieved_prediction)
                        instead of raw traces when possible (reduces self-reinforcement).
        """
        self.capacity = int(capacity)
        self.power = int(power)
        self.window_length = int(window_length)
        self.use_discrepancy = bool(use_discrepancy)
        self.memory_table = []


    # --- MINERVA2.store_sequence (REPLACEMENT) ---
    def store_sequence(self, sequence):
        """
        Flatten, sanitize, and store a sequence safely.
        We store unit-norm float32 traces (or small clipped residuals) to avoid overflow.
        """
        # flatten the provided sequence into a fixed-length 1D vector
        flattened_parts = []
        for item in sequence:
            for element in item:
                if isinstance(element, np.ndarray):
                    flattened_parts.append(element.flatten().astype(np.float32))
                elif isinstance(element, (list, tuple)) and any(isinstance(el, np.ndarray) for el in element):
                    for el in element:
                        if isinstance(el, np.ndarray):
                            flattened_parts.append(el.flatten().astype(np.float32))
                        else:
                            flattened_parts.append(np.array([el], dtype=np.float32))
                else:
                    flattened_parts.append(np.array([element], dtype=np.float32))
        if len(flattened_parts) == 0:
            return
        flattened = np.concatenate(flattened_parts).astype(np.float32)

        # clip absolute values for safety (avoid storing outlier large numbers)
        MAX_ABS_STORE = 1e2  # conservative; adjust down if needed
        if np.any(np.abs(flattened) > MAX_ABS_STORE):
            flattened = np.clip(flattened, -MAX_ABS_STORE, MAX_ABS_STORE)

        # normalize to unit norm for cosine retrieval stability (if norm > 0)
        norm = np.linalg.norm(flattened)
        if norm > 0 and not np.isnan(norm) and not np.isinf(norm):
            flattened = flattened / (norm + 1e-12)
        else:
            # if degenerate, skip storing
            return

        # capacity eviction policy
        if len(self.memory_table) >= self.capacity:
            del_idx = random.randint(0, len(self.memory_table) - 1)
            del self.memory_table[del_idx]

        # Discrepancy encoding: store residual = flattened - retrieved_prediction_slice
        if self.use_discrepancy and len(self.memory_table) > 0:
            try:
                retrieved = self.retrieve(sequence)
            except Exception:
                retrieved = None

            if retrieved is not None and len(retrieved) >= len(flattened):
                retrieved_slice = retrieved[:len(flattened)].astype(np.float32)
                residual = flattened - retrieved_slice
                # clip residual to reasonable values and (optionally) renormalize
                MAX_RESIDUAL_NORM = 5.0
                res_norm = np.linalg.norm(residual)
                if res_norm > 1e-8:
                    if res_norm > MAX_RESIDUAL_NORM:
                        residual = (residual / res_norm) * MAX_RESIDUAL_NORM
                    # normalize residual before storing to keep retrieval stable
                    residual_norm = np.linalg.norm(residual)
                    if residual_norm > 0:
                        residual = residual / (residual_norm + 1e-12)
                        self.memory_table.append(residual.astype(np.float32))
                        return
                    else:
                        # nothing meaningful to store
                        return

        # fallback: store raw normalized flattened trace
        self.memory_table.append(flattened.astype(np.float32))


    # --- MINERVA2.retrieve (REPLACEMENT) ---
    def retrieve(self, probe_sequence):
        if not self.memory_table:
            return None

        flattened_parts = []
        for item in probe_sequence:
            for element in item:
                if isinstance(element, np.ndarray):
                    flattened_parts.append(element.flatten().astype(np.float32))
                else:
                    flattened_parts.append(np.array([element], dtype=np.float32))
        probe_flat = np.concatenate(flattened_parts).astype(np.float32)

        # If probe is degenerate, return None
        probe_norm = np.linalg.norm(probe_flat)
        if probe_norm <= 0 or np.isnan(probe_norm) or np.isinf(probe_norm):
            return None
        # normalize probe for cosine
        probe_flat = probe_flat / (probe_norm + 1e-12)

        activations = []
        traces = self.memory_table
        # compute cosine sims safely (both probe and traces are unit-norm if stored by store_sequence)
        for trace in traces:
            # skip traces that are degenerate
            t = np.asarray(trace, dtype=np.float32)
            tn = np.linalg.norm(t)
            if tn <= 0 or np.isnan(tn) or np.isinf(tn):
                activations.append(0.0)
                continue
            # if trace length differs from probe, compare only first probe_len dims (padded comparisons are noisy)
            if len(probe_flat) > len(t):
                activations.append(0.0)
                continue
            # compute cosine (trace assumed unit or near-unit)
            cos_sim = float(np.dot(t[:len(probe_flat)], probe_flat) / ( (np.linalg.norm(t[:len(probe_flat)]) * 1.0) + 1e-12 ))
            # clamp numeric range and apply power (paper uses cube)
            cos_sim = max(min(cos_sim, 1.0), -1.0)
            activations.append(max(0.0, cos_sim) ** self.power)  # emphasize positives only (non-negative activation)

        total = float(np.sum(activations))
        if total <= 0:
            return None

        activations = np.array(activations, dtype=np.float32) / (total + 1e-12)
        # weighted sum to reconstruct a vector of the same size as stored traces
        retrieved = np.zeros_like(traces[0], dtype=np.float32)
        for i, t in enumerate(traces):
            retrieved += activations[i] * np.asarray(t, dtype=np.float32)
        return retrieved

    def get_similarity_score(self, probe_sequence):
        if not self.memory_table:
            return 0.0
        flattened_parts = []
        for item in probe_sequence:
            for element in item:
                if isinstance(element, np.ndarray):
                    flattened_parts.append(element.flatten())
                else:
                    flattened_parts.append(np.array([element]))
        probe_flat = np.concatenate(flattened_parts)
        max_sim = 0.0
        for trace in self.memory_table:
            norm_prod = np.linalg.norm(trace) * np.linalg.norm(probe_flat)
            if norm_prod > 0:
                sim = np.dot(trace, probe_flat) / norm_prod
                max_sim = max(max_sim, sim)
        return max_sim

    def clear(self):
        self.memory_table.clear()


class WorkingMemoryBuffer:
    def __init__(self, num_slots=2, slot_dim=100, state_dim=128):
        self.num_slots = num_slots
        self.slot_dim = slot_dim
        self.state_dim = state_dim
        self.slots = {i: np.zeros(slot_dim) for i in range(num_slots)}
        self.Q = {i: np.random.randn(slot_dim, state_dim) for i in range(num_slots)}

    def get_contents(self, current_state):
        keys = {}
        matches = {}
        for i in range(self.num_slots):
            keys[i] = self.Q[i] @ current_state
            if np.linalg.norm(self.slots[i]) > 0:
                diff1 = np.linalg.norm(self.slots[i] - keys[i])
                diff2 = np.linalg.norm(keys[i] - self.slots[i])
                matches[i] = 1.0 / (1.0 + diff1 + diff2)
            else:
                matches[i] = 0.0

        contents = []
        for i in range(self.num_slots):
            contents.extend(self.slots[i])
            contents.append(matches[i])
        return np.array(contents)

    def store_in_slot(self, slot_idx, vector):
        if 0 <= slot_idx < self.num_slots:
            if len(vector) <= self.slot_dim:
                padded = np.zeros(self.slot_dim)
                padded[:len(vector)] = vector
                self.slots[slot_idx] = padded
            else:
                self.slots[slot_idx] = vector[:self.slot_dim]

    def clear(self):
        for i in range(self.num_slots):
            self.slots[i] = np.zeros(self.slot_dim)


class CogNGenAgent:
    def __init__(self, obs_space, action_space, state_dim=128, env_name=None):
        self.action_space = action_space
        self.num_external_actions = action_space.n
        self.num_internal_actions = 3
        self.state_dim = state_dim
        self.obs_shape = obs_space['image'].shape
        obs_flat_dim = int(np.prod(self.obs_shape))

        self.use_env_encoder = False
        self.perception_matrix = np.random.randn(state_dim, obs_flat_dim) * 0.01

        # environment identification (for MultiRoom internal-epsilon behavior)
        self.env_name = env_name if env_name is not None else ''

        self.working_memory = WorkingMemoryBuffer(num_slots=2, slot_dim=100, state_dim=state_dim)
        wm_content_dim = 2 * 100 + 2
        dynamics_input_dim = state_dim + self.num_external_actions
        motor_input_dim = state_dim + wm_content_dim
        motor_output_dim = self.num_external_actions + self.num_internal_actions

        # split LRs for debugging / stability (paper uses 5e-4; we've kept motor somewhat conservative by default)
        proc_lr = 5e-4
        motor_lr = 5e-4

        self.procedural_memory = NGCCircuit(
            input_dim=dynamics_input_dim, output_dim=state_dim,
            hidden_layers=[128, 128], learning_rate=proc_lr
        )
        self.motor_control = NGCCircuit(
            input_dim=motor_input_dim, output_dim=motor_output_dim,
            hidden_layers=[512, 512], learning_rate=motor_lr
        )
        self.motor_control_target = NGCCircuit(
            input_dim=motor_input_dim, output_dim=motor_output_dim,
            hidden_layers=[512, 512], learning_rate=motor_lr
        )

        self.motor_control.hebb_scale = 5e-3   # reduce hebbian scale slightly (paper uses smaller for motor)
        self.procedural_memory.hebb_scale = 0.5  # reduce procedural hebb to reduce its influence early

        self.long_term_memory = MINERVA2(capacity=1_000_000, power=3, window_length=10, use_discrepancy=True)
        self.short_term_memory = MINERVA2(capacity=256, power=3, window_length=5, use_discrepancy=True)

        self.experience_buffer = deque(maxlen=10)
        self.start_transitions = []
        # prioritized qualities for start transitions (parallel list)
        self.start_transition_quality = []

        # replay control / prioritization parameters
        self.replay_enabled = False
        self.replay_success_threshold = 0.60
        self.replay_every = 5
        self.replay_batch = 4
        self.replay_updates = 1
        self.replay_lr_scale = 0.05

        self.gamma = 0.99
        self.epsilon_ext = 0.95
        self.epsilon_int = 0.0
        self.epsilon_min = 0.0

        self.r_ep_max = 1.0
        self.s_theta = 0.90
        self.eta_e = 0.05

        self.update_counter = 0
        # procedural warmup: skip procedural memory updates until this many episodes
        self.current_episode = 0
        self.procedural_warmup_episodes = 120
        self._update_target_network()

    def sample_prioritized_starts(self, k):
        """Sample up to k start transitions proportional to stored quality (non-negative).
        Returns a list of flat start transitions.
        """
        if not self.start_transitions:
            return []
        qualities = np.array(self.start_transition_quality, dtype=np.float32)
        scaled = np.maximum(qualities, 1e-6)
        probs = scaled / np.sum(scaled)
        k = min(k, len(self.start_transitions))
        idxs = np.random.choice(len(self.start_transitions), size=k, replace=False, p=probs)
        return [self.start_transitions[i] for i in idxs]

    def _update_target_network(self):
        for l, W in self.motor_control.W.items():
            self.motor_control_target.W[l] = W.copy()
        for l, b in self.motor_control.b.items():
            self.motor_control_target.b[l] = b.copy()
        if hasattr(self.motor_control, 'E'):
            for l, E in self.motor_control.E.items():
                self.motor_control_target.E[l] = E.copy()

    def _soft_update_target(self, tau=0.005):
        """Polyak averaging update for the motor target network."""
        for l, W in self.motor_control.W.items():
            self.motor_control_target.W[l] = (1.0 - tau) * self.motor_control_target.W[l] + tau * W.copy()
        for l, b in self.motor_control.b.items():
            self.motor_control_target.b[l] = (1.0 - tau) * self.motor_control_target.b[l] + tau * b.copy()
        if hasattr(self.motor_control, 'E'):
            for l, E in self.motor_control.E.items():
                self.motor_control_target.E[l] = (1.0 - tau) * self.motor_control_target.E[l] + tau * E.copy()

    def encode_observation(self, obs):
        image_flat = obs['image'].flatten()
        if self.use_env_encoder:
            state_vec = image_flat.astype(np.float32)
            norm = np.linalg.norm(state_vec)
            return state_vec / norm if norm > 0 else state_vec
        else:
            state_vec = self.perception_matrix @ image_flat
            norm = np.linalg.norm(state_vec)
            return state_vec / norm if norm > 0 else state_vec

    def choose_actions(self, state_vector):
        wm_contents = self.working_memory.get_contents(state_vector)
        motor_input = np.concatenate([state_vector, wm_contents])
        # normalize motor input for stability
        norm = np.linalg.norm(motor_input)
        if norm > 0:
            motor_input = motor_input / (norm + 1e-8)
        control_signals = self.motor_control.ancestral_projection(motor_input)
        c_ext = control_signals[:self.num_external_actions]
        c_int = control_signals[self.num_external_actions:]
        if random.random() < self.epsilon_ext:
            action_ext = random.randint(0, self.num_external_actions - 1)
        else:
            action_ext = int(np.argmax(c_ext))
        if random.random() < self.epsilon_int:
            action_int = random.randint(0, self.num_internal_actions - 1)
        else:
            action_int = int(np.argmax(c_int))
        return action_ext, action_int, c_ext, c_int

    def execute_internal_action(self, action_int, state_vector):
        if action_int == 0:
            return
        elif action_int == 1:
            self.working_memory.store_in_slot(0, state_vector)
        elif action_int == 2:
            self.working_memory.store_in_slot(1, state_vector)

    def compute_epistemic_reward(self, z_t, action_ext, z_t_next):
        action_onehot = np.zeros(self.num_external_actions)
        action_onehot[action_ext] = 1.0
        dynamics_input = np.concatenate([z_t, action_onehot])
        self.procedural_memory.settle(dynamics_input, z_t_next)
        r_ep_raw = 0.0
        for l in range(len(self.procedural_memory.e)):
            r_ep_raw += np.sum(self.procedural_memory.e[l] ** 2)
        self.r_ep_max = max(self.r_ep_max, r_ep_raw)
        r_ep_norm = r_ep_raw / self.r_ep_max if self.r_ep_max > 0 else 0.0
        self.short_term_memory.store_sequence([z_t_next])
        s_recall = self.short_term_memory.get_similarity_score([z_t_next])
        if s_recall <= self.s_theta:
            r_ep_filtered = self.eta_e * r_ep_norm
        else:
            r_ep_filtered = -0.1
        return r_ep_filtered

    def update_from_experience(self, experience):
        z_t, action_ext, action_int, r_ext, z_t_next, done = experience

        r_ep = self.compute_epistemic_reward(z_t, action_ext, z_t_next)
        total_reward = r_ext + r_ep

        # procedural update (Hebbian + Adam-on-Hebbian) - skip during warmup
        if getattr(self, 'current_episode', 0) >= getattr(self, 'procedural_warmup_episodes', 0):
            self.procedural_memory.update_weights()
        else:
            # option: do tiny procedural updates or none during warmup to avoid perturbing motor learning
            pass

        wm_contents = self.working_memory.get_contents(z_t)
        motor_input = np.concatenate([z_t, wm_contents])
        # normalize motor inputs
        norm = np.linalg.norm(motor_input)
        if norm > 0:
            motor_input = motor_input / (norm + 1e-8)
        wm_contents_next = self.working_memory.get_contents(z_t_next)
        motor_input_next = np.concatenate([z_t_next, wm_contents_next])
        norm_next = np.linalg.norm(motor_input_next)
        if norm_next > 0:
            motor_input_next = motor_input_next / (norm_next + 1e-8)

        current_output = self.motor_control.ancestral_projection(motor_input)
        next_output = self.motor_control_target.ancestral_projection(motor_input_next)

        # # debug: inspect next_output distribution
        # try:
        #     print(f"[dbg] next_output min/mean/max: {np.min(next_output):.6f}/{np.mean(next_output):.6f}/{np.max(next_output):.6f}")
        # except Exception:
        #     pass

        if done:
            target_ext = total_reward
            target_int = total_reward
        else:
            max_next_ext = np.max(next_output[:self.num_external_actions])
            max_next_int = np.max(next_output[self.num_external_actions:])
            target_ext = total_reward + self.gamma * max_next_ext
            target_int = total_reward + self.gamma * max_next_int

        # Clip TD deltas so a single update doesn't produce huge target jumps
        target_output = current_output.copy()
        if 0 <= action_ext < len(target_output):
            raw_td_ext = target_ext - current_output[action_ext]
            td_ext = np.clip(raw_td_ext, -1.0, 1.0)
            target_output[action_ext] = current_output[action_ext] + td_ext
        if self.num_external_actions + action_int < len(target_output):
            raw_td_int = target_int - current_output[self.num_external_actions + action_int]
            td_int = np.clip(raw_td_int, -1.0, 1.0)
            target_output[self.num_external_actions + action_int] = current_output[self.num_external_actions + action_int] + td_int

        # # debug: TD errors
        # try:
        #     td_ext = target_output[action_ext] - current_output[action_ext]
        #     td_int = target_output[self.num_external_actions + action_int] - current_output[self.num_external_actions + action_int]
        #     print(f"[dbg] TD ext/int: {td_ext:.6f}, {td_int:.6f}")
        # except Exception:
        #     pass

        # settle motor network and apply Hebbian+Adam updates
        self.motor_control.settle(motor_input, target_output)
        self.motor_control.update_weights()

        # # debug: motor weight norms after update
        # try:
        #     for l, W in self.motor_control.W.items():
        #         print(f"[dbg] motor W{l} norm: {np.linalg.norm(W):.6f}, maxabs: {np.max(np.abs(W)):.6f}")
        # except Exception:
        #     pass

        # increment update counter and sync target every 128 learning updates (paper)
        self.update_counter += 1
        if self.update_counter % 128 == 0:
            self._update_target_network()

    def _deserialize_transition(self, flat_transition):
        z_dim = self.state_dim
        expected_len = 2 * z_dim + 4
        if len(flat_transition) != expected_len:
            return None
        z_t = flat_transition[0:z_dim]
        action_ext = int(round(np.clip(flat_transition[z_dim], 0, self.num_external_actions - 1)))
        action_int = int(round(np.clip(flat_transition[z_dim + 1], 0, self.num_internal_actions - 1)))
        reward = float(flat_transition[z_dim + 2])
        z_t_next = flat_transition[z_dim + 3 : z_dim + 3 + z_dim]
        done = bool(flat_transition[z_dim + 3 + z_dim] > 0.5)
        return (z_t, action_ext, action_int, reward, z_t_next, done)

    def replay_experiences(self, transitions_per_update=16, num_updates=1):
        """Paper-consistent hetero-associative replay with safety checks:
        - iterative window completion using MINERVA
        - discrepancy-sanitized / normalized z vectors before updates
        - skip NaN/Inf or out-of-bounds predictions
        """
        if not self.start_transitions or not self.replay_enabled:
            return

        TRANS_LEN = 2 * self.state_dim + 4
        WINDOW_LEN = self.long_term_memory.window_length
        EXPECTED_RETRIEVED_LEN = WINDOW_LEN * TRANS_LEN
        # Norm sanity bounds: tune these to your online z norms; start conservative
        NORM_MIN = 1e-6
        NORM_MAX = 1e3
        SKIP_ON_BAD = True

        for _ in range(num_updates):
            starts = self.sample_prioritized_starts(k=min(8, len(self.start_transitions)))
            if not starts:
                continue

            collected = []
            for start_tuple in starts:
                episode_buffer = deque(maxlen=WINDOW_LEN)
                episode_buffer.append(start_tuple)

                for _ in range(WINDOW_LEN - 1):
                    probe_seq = list(episode_buffer)
                    retrieved_full_sequence = self.long_term_memory.retrieve(probe_seq)
                    if retrieved_full_sequence is None:
                        break

                    # Ensure retrieved length aligns with TRANS_LEN windows
                    if len(retrieved_full_sequence) % TRANS_LEN != 0:
                        # misaligned retrieval: skip this probe
                        print(f"[replay] retrieved length {len(retrieved_full_sequence)} not divisible by TRANS_LEN {TRANS_LEN}. skipping probe.")
                        break
                    if len(retrieved_full_sequence) != EXPECTED_RETRIEVED_LEN:
                        # prefer exact-length retrieved vectors to keep slicing aligned
                        print(f"[replay] unexpected retrieved length {len(retrieved_full_sequence)} (expected {EXPECTED_RETRIEVED_LEN}). skipping probe.")
                        break

                    next_index = len(probe_seq)
                    start_slice = next_index * TRANS_LEN
                    end_slice = start_slice + TRANS_LEN
                    if end_slice > len(retrieved_full_sequence):
                        break

                    predicted_flat_transition = retrieved_full_sequence[start_slice:end_slice]

                    # Guards: NaN/Inf
                    if np.any(np.isnan(predicted_flat_transition)) or np.any(np.isinf(predicted_flat_transition)):
                        print("[replay] predicted transition contains NaN/Inf; skipping.")
                        break

                    # Deserialize the predicted flat transition
                    next_tuple = self._deserialize_transition(predicted_flat_transition)
                    if not next_tuple:
                        break

                    # Unpack and normalize z vectors
                    z_t_r, action_ext_r, action_int_r, reward_r, z_t_next_r, done_r = next_tuple

                    def _norm_clip(z):
                        z = np.array(z, dtype=np.float32)
                        n = np.linalg.norm(z)
                        if n < NORM_MIN or np.isnan(n) or np.isinf(n):
                            return None
                        if n > NORM_MAX:
                            return None
                        return z / (n + 1e-8)

                    z_t_norm = _norm_clip(z_t_r)
                    z_t_next_norm = _norm_clip(z_t_next_r)

                    if z_t_norm is None or z_t_next_norm is None:
                        print("[replay] predicted z norms out of bounds; skipping predicted transition.")
                        if SKIP_ON_BAD:
                            break
                        else:
                            # Optionally clamp instead of breaking (not recommended initially)
                            if z_t_norm is None:
                                z_t_norm = np.clip(z_t_r, -1e2, 1e2)
                            if z_t_next_norm is None:
                                z_t_next_norm = np.clip(z_t_next_r, -1e2, 1e2)

                    sanitized = (z_t_norm, int(action_ext_r), int(action_int_r), float(reward_r), z_t_next_norm, bool(done_r))
                    episode_buffer.append(sanitized)

                    if sanitized[-1]:
                        break

                # add the reconstructed episode transitions to collected batch
                collected.extend(list(episode_buffer))
                if len(collected) >= transitions_per_update:
                    break

            # Apply updates with reduced LR for replay
            for experience in collected[:transitions_per_update]:
                z_t, a_ext, a_int, r_ext, z_t_next, done = experience
                # final safety check
                if np.any(np.isnan(z_t)) or np.any(np.isnan(z_t_next)):
                    print("[replay] skipping experience with NaN after sanitization.")
                    continue
                orig_lr = self.motor_control.learning_rate
                self.motor_control.learning_rate = orig_lr * self.replay_lr_scale
                try:
                    self.update_from_experience(experience)
                finally:
                    self.motor_control.learning_rate = orig_lr

            if collected:
                try:
                    self._soft_update_target()
                except Exception:
                    pass


    def store_experience(self, z_t, action_ext, action_int, reward, z_t_next, done):
        experience = (z_t, action_ext, action_int, reward, z_t_next, done)
        self.experience_buffer.append(experience)
        if len(self.experience_buffer) >= self.long_term_memory.window_length:
            sequence = list(self.experience_buffer)
            # before storing sequence:
            # normalize each z in the window to unit norm and clip
            sanitized_seq = []
            for (z_t, a_ext, a_int, r, z_t_next, done) in sequence:
                def _safe_z(z):
                    z = np.array(z, dtype=np.float32)
                    n = np.linalg.norm(z)
                    if n <= 0 or np.isnan(n) or np.isinf(n):
                        return np.zeros_like(z)
                    # clip raw elements then renormalize
                    z = np.clip(z, -1e2, 1e2)
                    return z / (np.linalg.norm(z) + 1e-12)
                sanitized_seq.append((_safe_z(z_t), a_ext, a_int, float(r), _safe_z(z_t_next), bool(done)))
            self.long_term_memory.store_sequence(sanitized_seq)

            if len(self.experience_buffer) == self.long_term_memory.window_length:
                # append start transition and compute its quality as the total return over the stored window
                self.start_transitions.append(sequence[0])
                try:
                    total_return = float(sum([t[3] for t in sequence]))
                except Exception:
                    total_return = 0.0
                self.start_transition_quality.append(total_return)

    def reset_episode(self):
        self.short_term_memory.clear()
        self.working_memory.clear()
        self.experience_buffer.clear()

    def decay_exploration_fast(self, episode, decay_episodes=50):
        """Decay exploration using the schedule described in the paper:
           external epsilon: linear decay from 0.95 -> 0.0 over decay_episodes (then 0)
           internal epsilon: usually 0.0; for MultiRoom tasks (env_name contains 'MultiRoom') decay 0.1 -> 0.0.
        """
        # external actions: rapid linear decay to 0
        if episode >= decay_episodes:
            self.epsilon_ext = 0.0
        else:
            self.epsilon_ext = 0.95 * (1.0 - (episode / float(decay_episodes)))
            # numerical safety clamp
            self.epsilon_ext = float(np.clip(self.epsilon_ext, 0.0, 0.95))

        # internal actions: default 0.0, except MultiRoom tasks start at 0.1 and decay to 0.0
        if self.env_name and 'MultiRoom' in str(self.env_name):
            if episode >= decay_episodes:
                self.epsilon_int = 0.0
            else:
                self.epsilon_int = 0.1 * (1.0 - (episode / float(decay_episodes)))
                self.epsilon_int = float(np.clip(self.epsilon_int, 0.0, 0.1))
        else:
            self.epsilon_int = 0.0
        return

    def debug_status(self, z_t=None):
        try:
            if z_t is None:
                return
            wm = self.working_memory.get_contents(z_t)
            motor_input = np.concatenate([z_t, wm])
            out = self.motor_control.ancestral_projection(motor_input)
            # procedural norms
            proc_norms = []
            try:
                for l, W in self.procedural_memory.W.items():
                    proc_norms.append(np.linalg.norm(W))
            except Exception:
                proc_norms = []
            proc_norm_str = '/'.join([f"{v:.2f}" for v in proc_norms]) if proc_norms else 'NA'
            print(f"[status] update_ctr={self.update_counter} LT_mem={len(self.long_term_memory.memory_table)} "
                  f"start_transitions={len(self.start_transitions)} motor_out mean/std/min/max: "
                  f"{out.mean():.4f}/{out.std():.4f}/{out.min():.4f}/{out.max():.4f} proc_W_norms:{proc_norm_str}")

        except Exception as e:
            print("[status] debug error:", e)


def train_cogngen(agent, env, num_episodes=500, start_replay_after=10):
    episode_rewards = []
    episode_lengths = []
    success_rates = []

    for episode in range(num_episodes):
        obs, info = env.reset()
        agent.reset_episode()
        total_reward = 0.0
        steps = 0
        done = False

        agent.current_episode = episode
        agent.decay_exploration_fast(episode, decay_episodes=50)
        z_t = agent.encode_observation(obs)

        # collect this episode's transitions (for further analyses / alternative storage)
        episode_transitions = []

        while not done:
            action_ext, action_int, c_ext, c_int = agent.choose_actions(z_t)
            agent.execute_internal_action(action_int, z_t)
            next_obs, reward, terminated, truncated, info = env.step(action_ext)
            done = terminated or truncated
            z_t_next = agent.encode_observation(next_obs)
            agent.store_experience(z_t, action_ext, action_int, reward, z_t_next, done)
            # store to local episode list too
            episode_transitions.append((z_t.copy(), action_ext, action_int, reward, z_t_next.copy(), done))

            # ONLINE update (re-enabled) - learn from this immediate transition
            agent.update_from_experience((z_t, action_ext, action_int, reward, z_t_next, done))
            total_reward += reward
            steps += 1
            z_t = z_t_next

        # optionally: store entire episode start only for positive-return episodes (already stored via store_experience window)
        # enable replay when rolling success passes threshold and we've seen enough episodes
        episode_rewards.append(total_reward)
        episode_lengths.append(steps)
        success_rates.append(1.0 if done and not truncated else 0.0)

        if episode % 10 == 0:
            agent.debug_status(z_t)
            recent_success = np.mean(success_rates[-50:]) if len(success_rates) >= 50 else np.mean(success_rates)
            recent_length = np.mean(episode_lengths[-50:]) if len(episode_lengths) >= 50 else np.mean(episode_lengths)
            recent_reward = np.mean(episode_rewards[-50:]) if len(episode_rewards) >= 50 else np.mean(episode_rewards)
            print(f"Episode {episode}: Success Rate = {recent_success*100:.2f}%, Avg Length = {recent_length:.1f}, Avg Reward = {recent_reward:.2f}, Epsilon = {agent.epsilon_ext:.3f}")

        # enable replay once rolling success passes threshold and we've seen enough episodes
        recent_success = np.mean(success_rates[-50:]) if len(success_rates) >= 50 else np.mean(success_rates)
        if (not agent.replay_enabled) and recent_success >= agent.replay_success_threshold and episode >= 200:
            agent.replay_enabled = True
            print(f"[replay] enabled at episode {episode} with recent_success={recent_success:.3f}")

        # schedule replay events infrequently
        if agent.replay_enabled and (episode % agent.replay_every == 0):
            agent.replay_experiences(transitions_per_update=agent.replay_batch, num_updates=agent.replay_updates)

    return episode_rewards, episode_lengths, success_rates


def plot_results(rewards, lengths, success_rates):
    """Plot training results"""
    episodes = range(len(rewards))

    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle('CogNGen Training Results (Paper-matched Implementation)', fontsize=16)

    window = 50
    rolling_rewards = [np.mean(rewards[max(0, i - window + 1): i + 1]) for i in range(len(rewards))]
    rolling_lengths = [np.mean(lengths[max(0, i - window + 1): i + 1]) for i in range(len(lengths))]
    rolling_success = [np.mean(success_rates[max(0, i - window + 1): i + 1]) for i in range(len(success_rates))]

    ax1.plot(episodes, rewards, alpha=0.3)
    ax1.plot(episodes, rolling_rewards, linewidth=2)
    ax1.set_title('Episode Rewards')
    ax1.set_xlabel('Episode')
    ax1.set_ylabel('Reward')
    ax1.grid(True)

    ax2.plot(episodes, lengths, alpha=0.3)
    ax2.plot(episodes, rolling_lengths, linewidth=2)
    ax2.set_title('Episode Lengths')
    ax2.set_xlabel('Episode')
    ax2.set_ylabel('Steps')
    ax2.grid(True)

    ax3.plot(episodes, rolling_success, linewidth=2)
    ax3.set_title('Success Rate (Rolling Average)')
    ax3.set_xlabel('Episode')
    ax3.set_ylabel('Success Rate')
    ax3.set_ylim(0, 1.05)
    ax3.grid(True)

    # recent success/failure bar
    recent_episodes = list(episodes)[-100:] if len(rewards) >= 100 else list(episodes)
    recent = success_rates[-100:] if len(success_rates) >= 100 else success_rates
    colors = ['green' if s == 1 else 'red' for s in recent]
    ax4.bar(recent_episodes, [1] * len(recent_episodes), color=colors, width=1.0)
    ax4.set_title('Recent Success/Failure')
    ax4.set_xlabel('Episode')
    ax4.set_yticks([0, 1])
    ax4.set_yticklabels(['Fail', 'Success'])

    plt.tight_layout()
    plt.show()


def main(num_episodes):
    print(f"Training CogNGen for {num_episodes} episodes...")
    env = gymnasium.make('MiniGrid-MemoryS7-v0', render_mode=None)
    env_name = None
    try:
        env_name = env.spec.id
    except Exception:
        try:
            env_name = env.unwrapped.spec.id
        except Exception:
            env_name = None
    agent = CogNGenAgent(env.observation_space, env.action_space, state_dim=128, env_name=env_name)
    rewards, lengths, success_rates = train_cogngen(agent, env, num_episodes)
    plot_results(rewards, lengths, success_rates)
    return plt.gcf()


if __name__ == "__main__":
    main(num_episodes=7000)