import 'https://cdn.jsdelivr.net/npm/@tensorflow/tfjs@4.22.0/dist/tf.min.js';
import { workerEvents } from '../events/constants.js';

let _globalCtx = {};
let _model = {};

const normalize = (value, min, max) => ((value - min) / (max - min) || 1);
const WEIGHTS = {
    price: 1,
    age: 1,
    category: 1,
    color: 1,
};

function makeContext(products, users) {
    const ages = users.map(u => u.age);
    const prices = products.map(p => p.price);

    const minAge = Math.min(...ages);
    const maxAge = Math.max(...ages);

    const minValue = Math.min(...prices);
    const maxValue = Math.max(...prices);

    const colors = [...new Set(products.map(p => p.color))];
    const categories = [...new Set(products.map(p => p.category))];

    const colorIndex = Object.fromEntries(
        colors.map((color, index) => [color, index])
    );
    const categoryIndex = Object.fromEntries(
        categories.map((category, index) => [category, index])
    );

    //Computar a média de idade dos compradores por produto
    // (ajuda a personalizar as recomendações)
    const midAge = (minAge + maxAge) / 2
    const ageSums = {}
    const ageCounts = {}

    users.forEach(user => {
        user.purchases.forEach(p => {
            ageSums[p.name] = (ageSums[p.name] || 0) + user.age
            ageCounts[p.name] = (ageCounts[p.name] || 0) + 1
        })
    })

    const productAgeAverages = Object.fromEntries(
        products.map(product => {
            const avgAge = ageCounts[product.name] / ageCounts[product.name] ||
                midAge

            return [product.name, normalize(avgAge, minAge, maxAge)]
        })
    )

    return {
        products,
        users,
        colorIndex,
        categoryIndex,
        minAge,
        maxAge,
        minPrice: minValue,
        maxPrice: maxValue,
        NumCategories: categories.length,
        numColors: colors.length,
        // price + age + color + categories
        dimensions: 2 + categories.length + colors.length,
    }
}

const oneHotWeighted = (index, length, weight) =>
    tf.oneHot(index, length).cast('float32').mul(weight)

function encodeProduct(product, context) {
    // normalizando dados para ficar de 0 a 1 e
    // aplicar o peso na recomendação
    const price = tf.tensor1d([
        normalize(
            product.price,
            context.minPrice,
            context.maxPrice
        ) * WEIGHTS.price
    ])
}

function encodeUser(user, context) {
    if (user.purchases.length) {
        return tf.stack(
            user.purchases.map(
                product => encodeProduct(product, context)
            )
        )
            .mean(0)
            .reshape([
                1,
                context.dimensions
            ])
    }
}

function createTrainingData(context) {
    const inputs = []
    const labels = []
    context.users.forEach(user => {
        const userVector = encodeUser(user, context).dataSync()
        context.products.forEach(product => {
            const productVector = encodeProduct(product, context).
                dataSync()

            const label = user.purchases.some(
                purchase => purchase.name === product.name ?
                1 :
                0
            )
            // combinar os vetores do usuário e do produto em um único vetor de entrada
            inputs.push([...userVector, ...productVector])
            labels.push(label)
        })
    })
    debugger
}

function configureNeuralNetAndTrain(trainData) {
    const model = tf.sequential();
    model.add(tf.layers.dense({
        inputShape: [trainData.inputDimention],
        units: 128,
        activation: 'relu'
    }));
    model.add(tf.layers.dense({
        units: 8,
        activation: 'relu'
    }));
    model.add(tf.layers.dense({
        units: 1,
        activation: 'sigmoid'
    }));

    model.compile({
        optimizer: tf.train.adam(),
        loss: 'binaryCrossentropy',
        metrics: ['accuracy']
    });

    const xs = tf.tensor2d(trainData.inputs);
    const ys = tf.tensor2d(trainData.labels, [trainData.labels.length, 1]);

    model.fit(xs, ys, {
        epochs: 10,
        batchSize: 32,
        callbacks: {
            onEpochEnd: (epoch, logs) => {
                postMessage({
                    type: workerEvents.trainingLog,
                    epoch,
                    loss: logs.loss,
                    accuracy: logs.acc
                });
            }
        }
    });

    return model;
}

async function trainModel({ users }) {
    console.log('Training model with users:', users)
    postMessage({ type: workerEvents.progressUpdate, progress: { progress: 50 } });
    const products = await (await fetch('/data/products.json')).json();

    const context = makeContext(products, users);
    
    _globalCtx = context;

    const trainData = createTrainingData(context);
    _model = configureNeuralNetAndTrain(createTrainingData(context));
    postMessage({
        type: workerEvents.trainingLog,
        epoch: 1,
        loss: 1,
        accuracy: 1
    });


    setTimeout(() => {
        postMessage({ type: workerEvents.progressUpdate, progress: { progress: 100 } });
        postMessage({ type: workerEvents.trainingComplete });
    }, 1000);


}
function recommend(user, ctx) {
    console.log('will recommend for user:', user)
    // postMessage({
    //     type: workerEvents.recommend,
    //     user,
    //     recommendations: []
    // });
}


const handlers = {
    [workerEvents.trainModel]: trainModel,
    [workerEvents.recommend]: d => recommend(d.user, _globalCtx),
};

self.onmessage = e => {
    const { action, ...data } = e.data;
    if (handlers[action]) handlers[action](data);
};
