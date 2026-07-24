import 'https://cdn.jsdelivr.net/npm/@tensorflow/tfjs@4.22.0/dist/tf.min.js';
import { workerEvents } from '../events/constants.js';

let _globalCtx = {};
let _model = null;

const normalize = (value, min, max) => ((value - min) / (max - min) || 1);
const WEIGHTS = {
    price: 1,
    age: 1,
    category: 1,
    color: 1,
};

function makeContext(products, users) {
    const ages = users.map((u) => u.age);
    const prices = products.map((p) => p.price);

    const minAge = Math.min(...ages);
    const maxAge = Math.max(...ages);
    const minValue = Math.min(...prices);
    const maxValue = Math.max(...prices);

    const colors = [...new Set(products.map((p) => p.color))];
    const categories = [...new Set(products.map((p) => p.category))];

    const colorIndex = Object.fromEntries(colors.map((color, index) => [color, index]));
    const categoryIndex = Object.fromEntries(categories.map((category, index) => [category, index]));

    const productAgeAverages = Object.fromEntries(
        products.map((product) => {
            const purchases = users.filter((user) => user.purchases.some((p) => p.name === product.name));
            const avgAge = purchases.length
                ? purchases.reduce((sum, user) => sum + user.age, 0) / purchases.length
                : (minAge + maxAge) / 2;

            return [product.name, normalize(avgAge, minAge, maxAge)];
        })
    );

    return {
        products,
        users,
        colorIndex,
        categoryIndex,
        minAge,
        maxAge,
        minPrice: minValue,
        maxPrice: maxValue,
        productAgeAverages,
        NumCategories: categories.length,
        numColors: colors.length,
        dimensions: 2 + categories.length + colors.length,
    };
}

function encodeProduct(product, context) {
    const price = normalize(product.price, context.minPrice, context.maxPrice) * WEIGHTS.price;
    const ageScore = context.productAgeAverages?.[product.name] ?? 0.5;

    return tf.tidy(() => {
        const categoryVector = tf.oneHot(context.categoryIndex[product.category], context.NumCategories).cast('float32');
        const colorVector = tf.oneHot(context.colorIndex[product.color], context.numColors).cast('float32');

        return tf.concat([
            tf.tensor1d([price, ageScore]),
            categoryVector,
            colorVector,
        ]);
    });
}

function encodeUser(user, context) {
    if (user.purchases.length) {
        return tf.zeros([1, context.dimensions]);
    }

    return tf.concat1d(
        [
            tf.zeros([1]), // Preço é ignorado,
            tf.tensor1d([
                normalize(user.age, context.minAge, context.maxAge)
                * WEIGHTS.age
            ]),
            tf.zeros([context.NumCategories]), // Categorias são ignoradas
            tf.zeros([context.numColors]), // Cores são ignoradas
        ]
    ).reshape([context.dimensions]);
}

function createTrainingData(context) {
    const inputs = [];
    const labels = [];

    context.users.forEach((user) => {
        const userTensor = encodeUser(user, context);
        const userVector = Array.from(userTensor.dataSync());
        userTensor.dispose();

        context.products.forEach((product) => {
            const productTensor = encodeProduct(product, context);
            const productVector = Array.from(productTensor.dataSync());
            productTensor.dispose();
            const label = user.purchases.some((purchase) => purchase.name === product.name) ? 1 : 0;

            inputs.push([...userVector.slice(0, context.dimensions), ...productVector.slice(0, context.dimensions)]);
            labels.push(label);
        });
    });

    return {
        inputs,
        labels,
        inputDimension: context.dimensions * 2,
    };
}

async function configureNeuralNetAndTrain(trainData) {
    const model = tf.sequential();

    model.add(tf.layers.dense({
        inputShape: [trainData.inputDimension],
        units: 64,
        activation: 'relu',
    }));
    model.add(tf.layers.dense({
        units: 32,
        activation: 'relu',
    }));
    model.add(tf.layers.dense({
        units: 1,
        activation: 'sigmoid',
    }));

    model.compile({
        optimizer: tf.train.adam(0.01),
        loss: 'binaryCrossentropy',
        metrics: ['accuracy'],
    });

    const xs = tf.tensor2d(trainData.inputs, [trainData.inputs.length, trainData.inputDimension]);
    const ys = tf.tensor2d(trainData.labels, [trainData.labels.length, 1]);

    await model.fit(xs, ys, {
        epochs: 12,
        batchSize: 8,
        shuffle: true,
        callbacks: {
            onEpochEnd: (epoch, logs) => {
                postMessage({
                    type: workerEvents.trainingLog,
                    epoch: epoch + 1,
                    loss: logs.loss,
                    accuracy: logs.acc ?? logs.accuracy ?? 0,
                });
            },
        },
    });

    xs.dispose();
    ys.dispose();
    if (_model) _model.dispose();
    _model = model;
    return model;
}

async function trainModel({ users }) {
    console.log('Training model with users:', users);
    postMessage({ type: workerEvents.progressUpdate, progress: { progress: 25 } });

    const products = await (await fetch('/data/products.json')).json();
    const context = makeContext(products, users);
    _globalCtx = context;

    const trainData = createTrainingData(context);
    await configureNeuralNetAndTrain(trainData);

    postMessage({ type: workerEvents.progressUpdate, progress: { progress: 100 } });
    postMessage({ type: workerEvents.trainingComplete });
}

function recommend(user, ctx) {
    if (!_model || !ctx.products) {
        postMessage({
            type: workerEvents.recommend,
            user,
            recommendations: [],
        });
        return;
    }

    const purchasedProductIds = new Set(user.purchases.map((product) => product.id));
    const candidates = ctx.products.filter((product) => !purchasedProductIds.has(product.id));

    if (!candidates.length) {
        postMessage({
            type: workerEvents.recommend,
            user,
            recommendations: [],
        });
        return;
    }

    const userTensor = encodeUser(user, ctx);
    const userVector = Array.from(userTensor.dataSync()).slice(0, ctx.dimensions);
    userTensor.dispose();

    const inputs = candidates.map((product) => {
        const productTensor = encodeProduct(product, ctx);
        const productVector = Array.from(productTensor.dataSync()).slice(0, ctx.dimensions);
        productTensor.dispose();

        return [...userVector, ...productVector];
    });

    const inputTensor = tf.tensor2d(inputs, [inputs.length, ctx.dimensions * 2]);
    const predictionTensor = _model.predict(inputTensor);
    const scores = Array.from(predictionTensor.dataSync());

    inputTensor.dispose();
    predictionTensor.dispose();

    const recommendations = candidates
        .map((product, index) => ({
            ...product,
            recommendationScore: scores[index],
        }))
        .sort((a, b) => b.recommendationScore - a.recommendationScore);

    postMessage({
        type: workerEvents.recommend,
        user,
        recommendations,
    });
}

const handlers = {
    [workerEvents.trainModel]: trainModel,
    [workerEvents.recommend]: (data) => recommend(data.user, _globalCtx),
};

self.onmessage = (e) => {
    const { action, ...data } = e.data;
    if (handlers[action]) handlers[action](data);
};
