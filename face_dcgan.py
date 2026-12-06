import tensorflow as tf
import tensorflow_datasets as tfds
import matplotlib.pyplot as plt

SIZE = 64
LATENT = 100
BATCH = 32
EPOCHS = 10
STEPS_PER_EPOCH = 100

print("Loading the face dataset. The first run downloads it.")
face_data = tfds.load(
    "lfw",
    split="train",
    shuffle_files=True,
    data_dir="/content/tfds_data",
)

def prepare(example):
    image = tf.image.resize(example["image"], (SIZE, SIZE))
    return image / 127.5 - 1.0

train_data = (
    face_data
    .map(prepare, num_parallel_calls=tf.data.AUTOTUNE)
    .shuffle(2048)
    .batch(BATCH, drop_remainder=True)
    .prefetch(tf.data.AUTOTUNE)
)

generator = tf.keras.Sequential([
    tf.keras.layers.Input((LATENT,)),
    tf.keras.layers.Dense(4 * 4 * 256),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.ReLU(),
    tf.keras.layers.Reshape((4, 4, 256)),
    tf.keras.layers.Conv2DTranspose(128, 4, 2, padding="same"),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.ReLU(),
    tf.keras.layers.Conv2DTranspose(64, 4, 2, padding="same"),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.ReLU(),
    tf.keras.layers.Conv2DTranspose(32, 4, 2, padding="same"),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.ReLU(),
    tf.keras.layers.Conv2DTranspose(
        3, 4, 2, padding="same", activation="tanh"
    ),
])

discriminator = tf.keras.Sequential([
    tf.keras.layers.Input((SIZE, SIZE, 3)),
    tf.keras.layers.Conv2D(64, 4, 2, padding="same"),
    tf.keras.layers.LeakyReLU(negative_slope=0.2),
    tf.keras.layers.Conv2D(128, 4, 2, padding="same"),
    tf.keras.layers.LeakyReLU(negative_slope=0.2),
    tf.keras.layers.Dropout(0.3),
    tf.keras.layers.Conv2D(256, 4, 2, padding="same"),
    tf.keras.layers.LeakyReLU(negative_slope=0.2),
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(1),
])

loss_fn = tf.keras.losses.BinaryCrossentropy(from_logits=True)
g_optimizer = tf.keras.optimizers.Adam(2e-4, beta_1=0.5)
d_optimizer = tf.keras.optimizers.Adam(2e-4, beta_1=0.5)

@tf.function
def train_step(real_images):
    noise = tf.random.normal((tf.shape(real_images)[0], LATENT))

    with tf.GradientTape() as g_tape, tf.GradientTape() as d_tape:
        fake_images = generator(noise, training=True)
        real_score = discriminator(real_images, training=True)
        fake_score = discriminator(fake_images, training=True)

        g_loss = loss_fn(tf.ones_like(fake_score), fake_score)
        d_loss = (
            loss_fn(tf.ones_like(real_score), real_score)
            + loss_fn(tf.zeros_like(fake_score), fake_score)
        )

    g_grads = g_tape.gradient(g_loss, generator.trainable_variables)
    d_grads = d_tape.gradient(d_loss, discriminator.trainable_variables)

    g_optimizer.apply_gradients(
        zip(g_grads, generator.trainable_variables)
    )
    d_optimizer.apply_gradients(
        zip(d_grads, discriminator.trainable_variables)
    )
    return g_loss, d_loss

for epoch in range(EPOCHS):
    for step, batch in enumerate(train_data):
        if step >= STEPS_PER_EPOCH:
            break
        g_loss, d_loss = train_step(batch)

    print(
        f"Epoch {epoch + 1}/{EPOCHS} - "
        f"Generator loss: {g_loss:.3f}, Discriminator loss: {d_loss:.3f}"
    )

noise = tf.random.normal((16, LATENT))
samples = (generator(noise, training=False) + 1) / 2

fig, axes = plt.subplots(4, 4, figsize=(7, 7))
for ax, image in zip(axes.flat, samples):
    ax.imshow(image.numpy())
    ax.axis("off")

plt.tight_layout()
plt.savefig("generated_faces.png", dpi=200)
plt.show()

