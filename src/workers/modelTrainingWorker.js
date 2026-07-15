import 'https://cdn.jsdelivr.net/npm/@tensorflow/tfjs@4.22.0/dist/tf.min.js';
import { workerEvents } from '../events/constants.js';

const normalize = (value, min, max) => ((value - min) / (max - min) || 1);

function makeContext(catalog, users) {
    const ages = users.map(u => u.age);
    const prices = catalog.map(p => p.price);

    const minAge = Math.min(...ages);
    const maxAge = Math.max(...ages);

    const minValue = Math.min(...prices);
    const maxValue = Math.max(...prices);

    const colors = [...new Set(catalog.map(p => p.color))];
    const categories = [...new Set(catalog.map(p => p.category))];

    const colorIndex = object.entries(
        categories.map((category,index) => {
            return [category, index];
        }))

        //Computar a média de idade dos compradores por produto
        // (ajuda a personalizar as recomendações)
        const midAge = (minAge + maxAge) / 2
        const ageSums = {}
        const ageCounts = {}

        users .forEach(user => {
            user.purchases.forEach(p => {
                ageSums[p.name] = (ageSums[p.name] || 0) + user.age
                ageCounts[p.name] = (ageCounts[p.name] || 0) + 1
            })
        })
        
        const productAgeAverages = Object.fromEntries(
            catalog.map(product => {
                const avgAge = ageCounts [product.name] / ageCounts[product.name] ||
                midAge

                return [product.name, normalize(avgAge, minAge, maxAge)]
            })
        )

        return {
            catalog,
            users,
            colorIndex,
            categoriesIndex,
            minAge,
            maxAge,
            minValue,
            maxValue,
            NumCategories: categories.length,
            numColors: colors.length,
            // price + age + color + categories
            dimensions: 2 + categories.length + colors.length,
        }
} 


async function trainModel({ users }) {
    console.log('Training model with users:', users)
    postMessage({ type: workerEvents.progressUpdate, progress: { progress: 50 } });
    const catalog = await (await fetch('/data/ products.json')).json();

    const context = makeContext( catalog, users );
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
