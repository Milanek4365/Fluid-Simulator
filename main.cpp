#include <SFML/Graphics.hpp>
#include <iostream>
#include <array>
#include <unordered_set>
#include <vector>
#include <random>
#include <ctime>
#include <chrono>

using namespace std;

const int WIDTH = 1920 -1;
const int HEIGHT = 600 -1;
const int CELL_SIZE = 30;
const int ARRAY_WIDTH = (WIDTH + 1) / CELL_SIZE;
const int ARRAY_HEIGHT = (HEIGHT + 1) / CELL_SIZE;
const int ARRAY_SIZE = ARRAY_WIDTH * ARRAY_HEIGHT;
const int PARTICLE_NUM = 2000;
const float PARTICLE_MASS = 1.f;
const float REST_DENSITY = 2.5f;
const float viscosityCoefficient = 0.01f;
const float surfaceTensionCoeff = 0.1f;
const float stiffnessCoeff = 100.f;
const int SUPPORT_RADIUS = 25;
const int SUPPORT_RADIUS_SQR = SUPPORT_RADIUS*SUPPORT_RADIUS;

default_random_engine random_gen(time(NULL));
uniform_int_distribution<int> randomWidth(0, WIDTH/2);
uniform_int_distribution<int> randomHeight(0, HEIGHT);
normal_distribution<float> normalRandom(0, 50.f);

array<vector<int>, ARRAY_SIZE> hashMap;

class particle {
    public:
    sf::Vector2f position;
    sf::Vector2f velocity;
    sf::Vector2f predictedVelocity;
    sf::Vector2f force;
    float density;
    float alpha;
    float alphaHelperVar;
    float kappa;
    float pressure;
    float predictedDensity;
    int key;
    vector<int> neighbors;
    particle(sf::Vector2f pos, sf::Vector2f vel = sf::Vector2f{0.f,0.f}) : position(pos), velocity(vel), force(sf::Vector2f{0,0}) {
        key = getKey();
    }
    void update(float dt) {
        position += velocity*dt;
        if(position.x < 0) {
            position.x = 0;
            velocity.x *= -0.3f;
        }
        if(position.x > WIDTH) {
            position.x = WIDTH;
            velocity.x *= -0.3f;
        }
        if(position.y < 0) {
            position.y = 0;
            velocity.y *= -0.3f;
        }
        if(position.y > HEIGHT) {
            position.y = HEIGHT;
            velocity.y *= -0.3f;
        }
    }
    int getKey() {
        key = int(position.y/CELL_SIZE)*ARRAY_WIDTH + int(position.x/CELL_SIZE);
        return key;
    }
    vector<int> getNeighbors() {
    int leftBorder = ((key%ARRAY_WIDTH==0)?0:-1);
    int rightBorder = (((key+1)%ARRAY_WIDTH==0)?1:2);
    int bottomBorder = ((key+ARRAY_WIDTH>=ARRAY_SIZE)?1:2);
    int topBorder = ((key < ARRAY_WIDTH)?0:-1);
    for(int i = leftBorder; i < rightBorder; i++) {
        for(int j = topBorder; j < bottomBorder; j++) {
            int soughtKey = key+i+j*ARRAY_WIDTH;
            neighbors.insert(neighbors.end(), hashMap[soughtKey].begin(), hashMap[soughtKey].end());
        }
    }
    return neighbors;
}
};


vector<particle> particles;


//distance Squared between to positions as an integer -> optimization
int getSquaredDistance(sf::Vector2f pos1, sf::Vector2f pos2) {
    float distX = pos2.x-pos1.x;
    float distY = pos2.y-pos1.y;
    return distX*distX + distY*distY;
}

sf::Vector2f getDistanceVec(sf::Vector2f pos1, sf::Vector2f pos2) {
    sf::Vector2f distance = {pos2.x-pos1.x, pos2.y-pos1.y};
    return distance;
}

int main()
{
    hashMap.fill({});
    particles.reserve(PARTICLE_NUM);
    float dt = 0.3;
    //creating the lookup tables
    //spiky
    const float spikyKernelConst = 4.77464829276;
    array<float, SUPPORT_RADIUS_SQR> spikyKernelLUT;
    for(int i = 0; i < SUPPORT_RADIUS_SQR; i++) {
        float x = sqrt(i)/float(SUPPORT_RADIUS);
        x = (1.0-x);
        spikyKernelLUT[i] = PARTICLE_MASS*PARTICLE_MASS*spikyKernelConst*x*x*x;
    }
    cout << spikyKernelLUT[0] << endl;
    //standard
    const float standardKernelConst = 1.56668147106;
    array<float, SUPPORT_RADIUS_SQR> standardKernelLUT;

    for(int i = 0; i < SUPPORT_RADIUS_SQR; i++) {
        float x = i/float(SUPPORT_RADIUS_SQR);
        x = 1.0 - x;
        standardKernelLUT[i] = PARTICLE_MASS*standardKernelConst*x*x*x;
    }
    
    array<float, SUPPORT_RADIUS_SQR> standardKernelGradientLUT;

    for(int i = 0; i < SUPPORT_RADIUS_SQR; i++) {
        float x = i/float(SUPPORT_RADIUS_SQR);
        x = 6*sqrt(x)*(1-x)*(1-x);
        standardKernelGradientLUT[i] = PARTICLE_MASS*standardKernelConst*x/(SUPPORT_RADIUS_SQR*SUPPORT_RADIUS);
    }

    array<float, SUPPORT_RADIUS_SQR> standardKernelLaplacianLUT;

    for(int i = 0; i < SUPPORT_RADIUS_SQR; i++) {
        float x = i/float(SUPPORT_RADIUS_SQR);
        float value = -30*x*x + 36*x -6;
        standardKernelLaplacianLUT[i] = surfaceTensionCoeff*PARTICLE_MASS*standardKernelConst*value;
    }

    //viscosity kernel
    const float viscosityKernelConst = 2.38732414638;
    array<float, SUPPORT_RADIUS_SQR> viscosityKernelLaplasianLUT;

    for(int i = 0; i < SUPPORT_RADIUS_SQR; i++) {
        float x = sqrt(x)/float(SUPPORT_RADIUS);
        float value = 6*(1-x);
        viscosityKernelLaplasianLUT[i] = viscosityCoefficient*PARTICLE_MASS*viscosityKernelConst*value;
    }

    sf::Image im({2*SUPPORT_RADIUS,2*SUPPORT_RADIUS});
    for(int i = -SUPPORT_RADIUS; i < SUPPORT_RADIUS; i++) {
        for(int j = -SUPPORT_RADIUS; j < SUPPORT_RADIUS; j++) {
            int distSqr = i*i+j*j;
            float alpha =int(255*standardKernelLUT[i*i+j*j]/(standardKernelConst*PARTICLE_MASS));
            if(distSqr<SUPPORT_RADIUS_SQR)im.setPixel({i+SUPPORT_RADIUS,j+SUPPORT_RADIUS},sf::Color{255,255,255,alpha});
            else im.setPixel({i+SUPPORT_RADIUS,j+SUPPORT_RADIUS},sf::Color{0,0,255,0});
        }
    }
    
    sf::Texture texture;
    texture.loadFromImage(im);
    sf::Sprite particleSprite(texture);
    particleSprite.setOrigin({SUPPORT_RADIUS,SUPPORT_RADIUS});
    



    chrono::steady_clock SteadyClock;
    for(int i = 0; i < PARTICLE_NUM; i++) {
        particles.emplace_back(sf::Vector2f{randomWidth(random_gen), randomHeight(random_gen)});//, sf::Vector2f{normalRandom(random_gen), normalRandom(random_gen)});
        //particles.emplace_back(sf::Vector2f{100+(i*10)%1000, 100+((i)/100)*10});
        hashMap[particles[i].key].push_back(i);
    }
    sf::CircleShape circle;
    circle.setFillColor(sf::Color::Green);
    circle.setRadius(3.f);

    auto window = sf::RenderWindow(sf::VideoMode({WIDTH+1, HEIGHT+1}), "CMake SFML Project");
    window.setFramerateLimit(144);
    int t = 0;
    chrono::steady_clock steady;
    auto t1 = steady.now();
    float averageDensity = 0.5f;
    while (window.isOpen())
    {
        float highestAlpha = 0.f;
        t++;
        if(t%1000==0) {
            chrono::duration<float> diff = steady.now() - t1;
            // stream the raw count (milliseconds) rather than the duration object itself AI
            cout << "time (s): " << diff.count() << '\n';
            t1 = steady.now();
        }
        hashMap.fill({});
        //updating the keys in spatial hashmap
        float highestSqrVelocity = 1.f;
        for(int i = 0; i < PARTICLE_NUM; i++) {
            particles[i].density = standardKernelLUT[0];
            particles[i].force = sf::Vector2f{0,0};
            highestSqrVelocity = max(highestSqrVelocity, particles[i].velocity.lengthSquared());
            particles[i].neighbors.clear();
        }

        for(int i = 0; i < PARTICLE_NUM; i++) {
            particle & thisParticle = particles[i];
            int newKey = thisParticle.getKey();
            vector<int> neighborsKeys = thisParticle.getNeighbors();
            hashMap[newKey].push_back(i);
            for(int j : neighborsKeys) {
                
                int distanceSqr = getSquaredDistance(thisParticle.position, particles[j].position);
                if(distanceSqr >= SUPPORT_RADIUS_SQR) continue;
                float density = standardKernelLUT[distanceSqr];
                
                averageDensity += 2*density;
                thisParticle.density += density;
                particles[j].density += density;
                particles[j].neighbors.push_back(i);
            }
        }
        float minLogAlpha = 0;
        float maxLogAlpha = 0;
        for(int i = 0; i < PARTICLE_NUM; i++) {
            particle & thisParticle = particles[i];
            thisParticle.alpha = 0;
            thisParticle.alphaHelperVar= 0;
            for(int j : particles[i].neighbors) {
                int distanceSqr = getSquaredDistance(thisParticle.position, particles[j].position);
                if(distanceSqr == 0 || distanceSqr >= SUPPORT_RADIUS_SQR) continue;
                float value = standardKernelLUT[distanceSqr];
                thisParticle.alpha += value;
                thisParticle.alphaHelperVar += value*value;
            }
            float al = thisParticle.alpha;
            thisParticle.alpha = al*al + thisParticle.alphaHelperVar;
            thisParticle.alpha = max(0.01f, thisParticle.alpha);
            thisParticle.alpha = thisParticle.density/thisParticle.alpha;
            thisParticle.alpha = max(0.01f, thisParticle.alpha);
            minLogAlpha = min(minLogAlpha, log(thisParticle.alpha));
            maxLogAlpha = max(maxLogAlpha, log(thisParticle.alpha));
        }
        averageDensity /= PARTICLE_NUM;
        //float highestDensity = 0.f;
        //float alphaCoefficient = 0.f;
        //alphaCoefficient = 255.f/highestDensity;
        //computing viscosity and surface tension forces
        for(int i = 0; i < PARTICLE_NUM; i++) {
            particle & thisParticle = particles[i];
            //thisParticle.force += {0.f, 500.f};
            vector<int> neighborsKeys = thisParticle.neighbors;
            sf::Vector2f viscosityForceField = {0.f,0.f};
            sf::Vector2f surfaceTensionForceField = {0.f,0.f};
            float density = thisParticle.density;
            //compute pressure at particle location
            for(int j : neighborsKeys) {
                if(j <= i) continue;
                particle & p = particles[j];
                sf::Vector2f velocityDiff = p.velocity-thisParticle.velocity;
                int distanceSqr = getSquaredDistance(p.position, thisParticle.position);
                if(distanceSqr >= SUPPORT_RADIUS_SQR) continue;
                viscosityForceField += velocityDiff*viscosityKernelLaplasianLUT[distanceSqr]/(p.density*density);
                if(distanceSqr < 5.0) continue;
                sf::Vector2f unitDistanceVector = getDistanceVec(thisParticle.position, p.position).normalized();
                surfaceTensionForceField += standardKernelLaplacianLUT[distanceSqr]/(p.density*density)*unitDistanceVector;
                thisParticle.force += viscosityForceField + surfaceTensionForceField;
                p.force -= (viscosityForceField + surfaceTensionForceField);
            }
        }
        for(int i = 0; i < PARTICLE_NUM ; i++) {
            particles[i].velocity += particles[i].force*dt;
        }
        
        
        //cfl time stamp
        dt = .4f/(sqrt(highestSqrVelocity));
        //cout << highestSqrVelocity << endl;
        for(int i = 0; i < PARTICLE_NUM; i++) {
            particles[i].predictedVelocity = particles[i].velocity;
        }
        float averageVar = 0;
        float maxError = 0;
        for(int i = 0; i < PARTICLE_NUM; i++) {
            particle & thisParticle = particles[i];
            thisParticle.predictedDensity = thisParticle.density;
            for(int j : thisParticle.neighbors) {
                sf::Vector2f distance = thisParticle.position - particles[j].position;
                sf::Vector2f velocityDiff = thisParticle.predictedVelocity - particles[j].predictedVelocity;
                float distanceSqr = distance.lengthSquared();
                if(distanceSqr == 0 || distanceSqr >= SUPPORT_RADIUS_SQR) continue;
                thisParticle.predictedDensity += distance.normalized().dot(velocityDiff)*standardKernelGradientLUT[distance.lengthSquared()]*dt;
            }
        }
        for(int i = 0; i < PARTICLE_NUM; i++) {
            particle & thisParticle = particles[i];
            thisParticle.kappa = thisParticle.alpha*(thisParticle.predictedDensity-REST_DENSITY)/(dt*dt);
            averageVar += thisParticle.kappa;
        }
        averageVar /= PARTICLE_NUM;
        for(int i = 0; i < PARTICLE_NUM; i++) {
            particle & thisParticle = particles[i];
            for(int j : thisParticle.neighbors) {
                sf::Vector2f distance = thisParticle.position - particles[j].position;
                float distanceSqr = distance.lengthSquared();
                if(distanceSqr == 0 || distanceSqr >= SUPPORT_RADIUS_SQR) continue;
                thisParticle.predictedVelocity += distance.normalized()*standardKernelGradientLUT[distanceSqr]*(thisParticle.kappa/thisParticle.density + particles[j].kappa/particles[j].density);
            }
        }
        for(int i = 0; i < PARTICLE_NUM; i++) {
            particles[i].velocity = particles[i].predictedVelocity;
        }


        cout << highestSqrVelocity << "           " << averageVar << endl;

        //updating velocities
        for(int i = 0; i < PARTICLE_NUM; i++) {
            //particles[i].velocity += particles[i].force*dt;
            if(particles[i].velocity.y < 20.0) particles[i].velocity.y += .1f;
            particles[i].update(dt);
        }
        
        while (const std::optional event = window.pollEvent())
        {
            if (event->is<sf::Event::Closed>())
            {
                window.close();
            }
        }
            window.clear();
            circle.setFillColor(sf::Color::Green);
            for(particle p : particles) {
                particleSprite.setPosition(p.position);
                float den = 200;
                //float blue = min(255.f, 2.5f*den*(20-den));
                //float redGreen = min(150.f, 5.f*den);
                particleSprite.setColor(sf::Color{50, 50, 150});
                //particleSprite.setColor(sf::Color{0, 10*abs(log(p.alpha)), 0});
                window.draw(particleSprite, sf::BlendAdd);
            }
            // particle & p0 = particles[0];
            // circle.setFillColor(sf::Color::Red);
            // for(int i : p0.neighbors) {
            //     particle & p = particles[i];
            //     if((p.position-p0.position).lengthSquared() < 1500) {
            //         circle.setPosition(particles[i].position);
            //     window.draw(circle);
            //     }
                
            // }
            window.display();
        
    }
}
