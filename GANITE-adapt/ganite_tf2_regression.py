import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import Dense, Input, Concatenate
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.initializers import GlorotNormal
from utils import xavier_init, batch_generator
from tensorflow.keras.utils import plot_model




def ganite(train_x, train_t, train_y, test_x, parameters):
    """GANITE module rewritten in TensorFlow 2.x.

    Args:
        - train_x: features in training data
        - train_t: treatments in training data
        - train_y: observed outcomes in training data
        - test_x: features in testing data
        - parameters: GANITE network parameters
          - h_dim: hidden dimensions
          - batch_size: the number of samples in each batch
          - iterations: the number of iterations for training
          - alpha: hyper-parameter to adjust the loss importance

    Returns:
        - test_y_hat: estimated potential outcome for testing set
    """
    # Parameters
    h_dim = parameters['h_dim']
    batch_size = parameters['batch_size']
    iterations = parameters['iteration']
    alpha = parameters['alpha']

    no, dim = train_x.shape

    # Define the generator network
    def build_generator():
        x_input = Input(shape=(dim,))
        t_input = Input(shape=(1,))
        y_input = Input(shape=(1,))

        concat_input = Concatenate()([x_input, t_input, y_input])
        h1 = Dense(h_dim, activation='relu', kernel_initializer=GlorotNormal())(concat_input)
        h2 = Dense(h_dim, activation='relu', kernel_initializer=GlorotNormal())(h1)   # xavier_init()

        # Output for t=0
        h31 = Dense(h_dim, activation='relu', kernel_initializer=GlorotNormal())(h2)
        y_t0 = Dense(1, kernel_initializer=GlorotNormal())(h31)

        # Output for t=1
        h41 = Dense(h_dim, activation='relu', kernel_initializer=GlorotNormal())(h2)
        y_t1 = Dense(1, kernel_initializer=GlorotNormal())(h41)

        y_output = Concatenate()([y_t0, y_t1])
        return Model(inputs=[x_input, t_input, y_input], outputs=y_output)

    # Define the discriminator network
    def build_discriminator():
        x_input = Input(shape=(dim,))
        y0_input = Input(shape=(1,))
        y1_input = Input(shape=(1,))

        concat_input = Concatenate()([x_input, y0_input, y1_input])
        h1 = Dense(h_dim, activation='relu', kernel_initializer=GlorotNormal())(concat_input)
        h2 = Dense(h_dim, activation='relu', kernel_initializer=GlorotNormal())(h1)
        t_output = Dense(1, kernel_initializer=GlorotNormal())(h2)
        return Model(inputs=[x_input, y0_input, y1_input], outputs=t_output)

    # Define the inference network
    def build_inference():
        x_input = Input(shape=(dim,))

        h1 = Dense(h_dim, activation='relu', kernel_initializer=GlorotNormal())(x_input)
        h2 = Dense(h_dim, activation='relu', kernel_initializer=GlorotNormal())(h1)

        # Output for t=0
        h31 = Dense(h_dim, activation='relu', kernel_initializer=GlorotNormal())(h2)
        y_t0 = Dense(1, kernel_initializer=GlorotNormal())(h31)

        # Output for t=1
        h41 = Dense(h_dim, activation='relu', kernel_initializer=GlorotNormal())(h2)
        y_t1 = Dense(1, kernel_initializer=GlorotNormal())(h41)

        y_output = Concatenate()([y_t0, y_t1])
        return Model(inputs=x_input, outputs=y_output)

    # Build models
    generator = build_generator()
    discriminator = build_discriminator()
    inference = build_inference()
    plot_model(generator, to_file='./plt_figure/generator.png', show_shapes=True, show_layer_names=True)
    plot_model(discriminator, to_file='./plt_figure/discriminator.png', show_shapes=True, show_layer_names=True)
    plot_model(inference, to_file='./plt_figure/inference.png', show_shapes=True, show_layer_names=True)

    # Optimizers
    g_optimizer = Adam()
    d_optimizer = Adam()
    i_optimizer = Adam()

    # Loss functions
    bce = tf.keras.losses.MeanSquaredError()

    # Training generator and discriminator
    print('Start training Generator and Discriminator')
    for it in range(iterations):
        for _ in range(2):  # Train discriminator more frequently
            X_mb, T_mb, Y_mb = batch_generator(train_x, train_t, train_y, batch_size)
            with tf.GradientTape() as tape:
                Y_tilde = generator([X_mb, T_mb, Y_mb], training=True)
                input0 = (1. - T_mb) * Y_mb + T_mb * tf.reshape(Y_tilde[:, 0], [-1, 1])
                input1 = T_mb * Y_mb + (1. - T_mb) * tf.reshape(Y_tilde[:, 1], [-1, 1])
                D_logit = discriminator([X_mb, input0, input1], training=True)
                D_loss = bce(T_mb, D_logit)
            d_grads = tape.gradient(D_loss, discriminator.trainable_weights)
            d_optimizer.apply_gradients(zip(d_grads, discriminator.trainable_weights))

        X_mb, T_mb, Y_mb = batch_generator(train_x, train_t, train_y, batch_size)
        with tf.GradientTape() as tape:
            Y_tilde = generator([X_mb, T_mb, Y_mb], training=True)
            input0 = (1. - T_mb) * Y_mb + T_mb * tf.reshape(Y_tilde[:, 0], [-1, 1])
            input1 = T_mb * Y_mb + (1. - T_mb) * tf.reshape(Y_tilde[:, 1], [-1, 1])
            D_logit = discriminator([X_mb, input0, input1], training=True)
            G_loss_GAN = -tf.reduce_mean(D_logit)
            G_loss_Factual = bce(Y_mb, T_mb * tf.reshape(Y_tilde[:, 1], [-1, 1]) +
                                 (1. - T_mb) * tf.reshape(Y_tilde[:, 0], [-1, 1]))
            G_loss = G_loss_Factual + alpha * G_loss_GAN
        g_grads = tape.gradient(G_loss, generator.trainable_weights)
        g_optimizer.apply_gradients(zip(g_grads, generator.trainable_weights))

        if it % 1000 == 0:
            print(f'Iteration: {it}/{iterations}, D loss: {D_loss.numpy():.4f}, G loss: {G_loss.numpy():.4f}')
            

    # Training inference network
    print('Start training Inference network')
    for it in range(iterations):
        X_mb, T_mb, Y_mb = batch_generator(train_x, train_t, train_y, batch_size)
        with tf.GradientTape() as tape:
            Y_tilde = generator([X_mb, T_mb, Y_mb], training=False)
            Y_hat = inference(X_mb, training=True)
            I_loss1 = bce(T_mb * Y_mb + (1 - T_mb) * tf.reshape(Y_tilde[:, 1], [-1, 1]),
                          tf.reshape(Y_hat[:, 1], [-1, 1]))
            I_loss2 = bce((1 - T_mb) * Y_mb + T_mb * tf.reshape(Y_tilde[:, 0], [-1, 1]),
                          tf.reshape(Y_hat[:, 0], [-1, 1]))
            I_loss = I_loss1 + I_loss2
        i_grads = tape.gradient(I_loss, inference.trainable_weights)
        i_optimizer.apply_gradients(zip(i_grads, inference.trainable_weights))

        if it % 1000 == 0:
            print(f'Iteration: {it}/{iterations}, I loss: {I_loss.numpy():.4f}')

    # Generate the potential outcomes
    test_y_hat = inference.predict(test_x)
    
    # 保存整个模型
    inference.save('./a.pb',save_format='tf')
    # logger.info('model saved to {}'.format(model_path))

    # # 加载模型文件
    # from keras.models import load_model
    # model = load_model(model_path,custom_objects={'focal_loss':binary_focal_loss})  # ,custom_objects={'sum_loss':sum_loss}
    # print('model loaded',model.summary())
    return test_y_hat
