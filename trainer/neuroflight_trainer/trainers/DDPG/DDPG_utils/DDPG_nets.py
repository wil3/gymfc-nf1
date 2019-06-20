import tensorflow as tf
import tensorflow.contrib as tc
import numpy as np

# ===========================
#   Actor and Critic DNNs
# ===========================

class ActorNetwork(object):
    """
    Input to the network is the state, output is the action
    under a deterministic policy.

    The output layer activation is a tanh to keep the action
    between -action_bound and action_bound
    """

    def __init__(self, sess, state_dim, action_dim, action_bound, learning_rate, tau, batch_size, layer_norm=True, hidden_config=[400,300]): # Layer norm was false
        self.sess = sess
        self.s_dim = state_dim
        self.a_dim = action_dim
        self.action_bound = action_bound
        self.learning_rate = learning_rate
        self.tau = tau
        self.batch_size = batch_size
        self.layer_norm = layer_norm

        # Actor Network
        self.inputs, self.out, self.scaled_out = self.create_actor_network(scope_name='Actor', layer_norm=self.layer_norm, hidden_config=hidden_config)

        self.network_params = tf.trainable_variables()

        # Target Network
        self.target_inputs, self.target_out, self.target_scaled_out = self.create_actor_network(scope_name='TargetActor', layer_norm=self.layer_norm, hidden_config=hidden_config)

        self.target_network_params = tf.trainable_variables()[
            len(self.network_params):]

        # Op for periodically updating target network with online network
        # weights
        self.update_target_network_params = \
            [self.target_network_params[i].assign(tf.multiply(self.network_params[i], self.tau) +
                                                  tf.multiply(self.target_network_params[i], 1. - self.tau))
                for i in range(len(self.target_network_params))]

        # This gradient will be provided by the critic network
        self.action_gradient = tf.placeholder(tf.float32, shape=(None, self.a_dim))

        # Combine the gradients here
        self.unnormalized_actor_gradients = tf.gradients(
            self.scaled_out, self.network_params, -self.action_gradient)
        self.actor_gradients = list(map(lambda x: tf.div(x, self.batch_size), self.unnormalized_actor_gradients))

        # Optimization Op
        self.optimize = tf.train.AdamOptimizer(self.learning_rate).\
            apply_gradients(zip(self.actor_gradients, self.network_params))

        self.num_trainable_vars = len(
            self.network_params) + len(self.target_network_params)

    def create_actor_network(self, scope_name='Actor', layer_norm=True, hidden_config=[400,300]):
        inputs = tf.placeholder(tf.float32, shape=(None, self.s_dim), name='state_input')
        net = inputs
        for idx, hidden_size in enumerate(hidden_config):
            with tf.variable_scope(scope_name + '_fc' + str(idx+1)):
                # Fully connected layer
                net = tf.layers.dense(net, hidden_size)
                if layer_norm:
                    net = tc.layers.layer_norm(net, center=True, scale=True)
                net = tf.nn.relu(net)
        
        with tf.variable_scope(scope_name + '_out'):
            # Output layer - weights are init to Uniform[-3e-3, 3e-3]
            out = tf.layers.dense(net, self.a_dim, activation=tf.nn.tanh, kernel_initializer=tf.random_uniform_initializer(minval=-3e-3, maxval=3e-3))
            
            # Scale output to -action_bound to action_bound
            scaled_out = tf.multiply(out, self.action_bound)
        return inputs, out, scaled_out

    def train(self, inputs, a_gradient):
        self.sess.run(self.optimize, feed_dict={
            self.inputs: inputs,
            self.action_gradient: a_gradient
        })

    def predict(self, inputs):
        return self.sess.run(self.scaled_out, feed_dict={
            self.inputs: inputs
        })

    def predict_target(self, inputs):
        return self.sess.run(self.target_scaled_out, feed_dict={
            self.target_inputs: inputs
        })

    def update_target_network(self):
        self.sess.run(self.update_target_network_params)

    def get_num_trainable_vars(self):
        return self.num_trainable_vars


class CriticNetwork(object):
    """
    Input to the network is the state and action, output is Q(s,a).
    The action must be obtained from the output of the Actor network.

    """

    def __init__(self, sess, state_dim, action_dim, learning_rate, tau, gamma, num_actor_vars, layer_norm=True, hidden_config=[400,300]): # Layer norm was false
        self.sess = sess
        self.s_dim = state_dim
        self.a_dim = action_dim
        self.learning_rate = learning_rate
        self.tau = tau
        self.gamma = gamma
        self.layer_norm = layer_norm

        # Create the critic network
        self.inputs, self.action, self.out = self.create_critic_network(scope_name='Critic', layer_norm=self.layer_norm, hidden_config=hidden_config)

        self.network_params = tf.trainable_variables()[num_actor_vars:]

        # Target Network
        self.target_inputs, self.target_action, self.target_out = self.create_critic_network(scope_name='TargetCritic', layer_norm=self.layer_norm, hidden_config=hidden_config)

        self.target_network_params = tf.trainable_variables()[(len(self.network_params) + num_actor_vars):]

        # Op for periodically updating target network with online network
        # weights with regularization
        self.update_target_network_params = \
            [self.target_network_params[i].assign(tf.multiply(self.network_params[i], self.tau) \
            + tf.multiply(self.target_network_params[i], 1. - self.tau))
                for i in range(len(self.target_network_params))]

        # Network target (y_i)
        self.predicted_q_value = tf.placeholder(tf.float32, shape=(None, 1))

        # Weighting
        self.importance_weights = tf.placeholder(tf.float32, shape=(None, 1))

        # Define loss and optimization Op
        self.loss = tf.reduce_mean(self.importance_weights * tf.squared_difference(self.predicted_q_value,self.out))
        self.optimize = tf.train.AdamOptimizer(
            self.learning_rate).minimize(self.loss)

        # Get the gradient of the net w.r.t. the action.
        # For each action in the minibatch (i.e., for each x in xs),
        # this will sum up the gradients of each critic output in the minibatch
        # w.r.t. that action. Each output is independent of all
        # actions except for one.
        self.action_grads = tf.gradients(self.out, self.action)

    def create_critic_network(self, scope_name='Critic', layer_norm=True, hidden_config=[400,300]):
        inputs = tf.placeholder(tf.float32, shape=(None, self.s_dim), name='state_input')
        action = tf.placeholder(tf.float32, shape=(None, self.a_dim), name='action_taken')
        net = inputs
        for idx, hidden_size in enumerate(hidden_config):
            with tf.variable_scope(scope_name + '_fc' + str(idx+1)):
                # Fully connected layer
                net = tf.layers.dense(net, hidden_size)
                if layer_norm:
                    net = tc.layers.layer_norm(net, center=True, scale=True)
                net = tf.nn.relu(net)
            if idx == 0:
                net = tf.concat([net,action],axis=-1)
        
        with tf.variable_scope(scope_name + '_out'):
            # Output layer - weights are init to Uniform[-3e-3, 3e-3]
            out = tf.layers.dense(net, 1, kernel_initializer=tf.random_uniform_initializer(minval=-3e-3, maxval=3e-3))
        
        return inputs, action, out

    def train(self, inputs, action, predicted_q_value, importance_weights):
        return self.sess.run([self.out, self.optimize], feed_dict={
            self.inputs: inputs,
            self.action: action,
            self.predicted_q_value: predicted_q_value,
            self.importance_weights: importance_weights
        })

    def predict(self, inputs, action):
        return self.sess.run(self.out, feed_dict={
            self.inputs: inputs,
            self.action: action
        })

    def predict_target(self, inputs, action):
        return self.sess.run(self.target_out, feed_dict={
            self.target_inputs: inputs,
            self.target_action: action
        })

    def action_gradients(self, inputs, actions):
        return self.sess.run(self.action_grads, feed_dict={
            self.inputs: inputs,
            self.action: actions
        })

    def update_target_network(self):
        self.sess.run(self.update_target_network_params)