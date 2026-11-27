% 2D FDTD PML
%BASED ON PAPER :
%Book "Acoustics in Moving Inhomogeneous Media"
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%


clear all
close all;

xDim = 300;       %nodes in x direction
yDim = 150;       % in y direction
c = 1480;        %speed of sound in water m/s
rho0 = 1000;     %densitykg/m^3
dx = 0.01;        %distance between nodes

K = rho0*c^2;    %adiabatic bulk modulus,

b=1/rho0;

%f=2000;          % source freq
%omega=2*pi*f;

t0 = 50;       %index time of gaussian pulse peak
width = 20;     %peakyness of gaussian pulse


%%
p=zeros(xDim,yDim);
ux = zeros(xDim-1,yDim);
uy = zeros(xDim,yDim-1);

alpha_x=zeros(xDim,yDim);
alpha_y=zeros(xDim,yDim);

psi_x=zeros(xDim,yDim);
psi_y=zeros(xDim,yDim);
psi_xy=zeros(xDim,yDim);

%%

%coP = (dt/dx) * rho0 * c^2; %pressure scalar difference co-efficient
%coU = (dt/dx) / rho0;       %velocity vector difference co-efficient


dt = dx/(2*sqrt(ndims(p))*c); %time step

step=dt/dx;
%% PML region

alpha_max=500000;    % max attenuation
G=5;                 % gradual growth
N_pml_width  = 10;   % length of pml region( x and Y

for nx=1:N_pml_width
    
    %x
    alpha_x(N_pml_width -nx+1,:)=alpha_max*(nx/N_pml_width )^G  ; % attenuaton coefficient x direction
    alpha_x(xDim-N_pml_width +nx,:)=0*alpha_max*(nx/N_pml_width )^G;
    %y
    alpha_y(:,N_pml_width -nx+1)=alpha_max*(nx/N_pml_width )^G  ; % attenuaton coefficient Y direction alphaY
    alpha_y(:,yDim-N_pml_width +nx)=alpha_max*(nx/N_pml_width )^G;
    
%     %x
%     alpha_x(N_pml_width -nx+1,:)=(0.5*alpha_max/dt)*(nx/N_pml_width )^G  ; % attenuaton coefficient x direction
%     alpha_x(xDim-N_pml_width +nx,:)=(0.5*alpha_max/dt)*(nx/N_pml_width )^G;
%     %y
%     alpha_y(:,N_pml_width -nx+1)=(0.5*alpha_max/dt)*(nx/N_pml_width )^G  ; % attenuaton coefficient Y direction alphaY
%     alpha_y(:,yDim-N_pml_width +nx)=(0.5*alpha_max/dt)*(nx/N_pml_width )^G;
    
    
    
end

%ploting
x=(1:xDim)*dx; % x axis
y=(1:yDim)*dx; % y axis
[Y, X]=meshgrid(x,y); % change in mesh and transpose

% figure(1)
% surf(X,Y,alpha_x.'); hold on; surf(X,Y,alpha_y.');
% view([90,90])
% 
    duxdx = (1/dx)*([-ux(1,:); ux(1:end-1,:) - ux(2:end,:); ux(end,:)]);
    duydy = (1/dx)*([-uy(:,1), uy(:,1:end-1) - uy(:,2:end), uy(:,end)]);

    pOld = p;
    pOldOld = pOld;
    uxOld = ux;
    uxOldOld = uxOld;
    uyOld = uy;
    uyOldOld = uyOld;

    psi_xOld = psi_x;
    psi_xOldOld = psi_xOld;
    psi_yOld = psi_y;
    psi_yOldOld = psi_yOld;
    psi_xyOld = psi_xy;
    psi_xyOldOld = psi_xyOld;

%% test
for n=1:2000 %
    
%     
%           ux = ux -((step.*b).*( p(1:end-1,:) - p(2:end,:) ))     ;  %80x49???/
%           uy= uy -((step.*b).*( p(:,1:end-1) - p(:,2:end)  )) ;
%     
%             %pressure
%           p =p -((step.*K) .*   ( ([zeros(1,yDim); ux] - [ux; zeros(1,yDim)]) ...
%              + ([zeros(xDim,1), uy] - [uy, zeros(xDim,1)]) ));
%      
%                 % source
%           p(ceil(xDim/2),ceil(yDim/4)) = exp(-.5 * ((n-t0)/width).^2);
%     
    
    %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    
    
    %pressure
    p = 1./(1 + dt*(alpha_x+alpha_y)).*(pOldOld - dt * K .* (duxdx + duydy ) ... 
        + dt * (psi_xOld + psi_yOld - psi_xyOld));

%     p = pOldOld - dt * K .* (duxdx + duydy ) ... 
%         + dt * (psi_xOld + psi_yOld - psi_xyOld) ...
%         - dt * ((alpha_x.*pOld) + (alpha_y.*pOld)) ;

    %     p =p -((step.*K) .*   ( ([zeros(1,yDim); ux] - [ux; zeros(1,yDim)]) ...
%         + ([zeros(xDim,1), uy] - [uy, zeros(xDim,1)]) ))... 
%         +dt.* (psi_x + psi_y - psi_xy) ...
%         - dt.* ((alpha_x.*p) + (alpha_y.*p)) ;
%     
       

    % velocity
    ux = 1./(1 + dt.*(0.5*(alpha_x(1:end-1,:)+alpha_x(2:end,:)))).*(uxOldOld -((step.*b).*( pOld(1:end-1,:) - pOld(2:end,:) )))   ;  %80x49???/ 1:end-1
    uy= 1./(1 + dt.*(0.5*(alpha_y(:,1:end-1)+alpha_y(:,2:end)))).*(uyOldOld -((step.*b).*( pOld(:,1:end-1) - pOld(:,2:end)  )));
%     ux = uxOldOld -((step.*b).*( pOld(1:end-1,:) - pOld(2:end,:) ))  -dt.*(0.5*(alpha_x(1:end-1,:)+alpha_x(2:end,:)).*uxOld)   ;  %80x49???/ 1:end-1
%     uy= uyOldOld -((step.*b).*( pOld(:,1:end-1) - pOld(:,2:end)  ))  -dt.*(0.5*(alpha_y(:,1:end-1)+alpha_y(:,2:end)).*uyOld);

     duxdx = (1/dx)*([-ux(1,:); ux(1:end-1,:) - ux(2:end,:); ux(end,:)]);
     duydy = (1/dx)*([-uy(:,1), uy(:,1:end-1) - uy(:,2:end), uy(:,end)]);    

    %PML coeff
%     psi_x = psi_x -   ((alpha_y.*K.*step).*  ([zeros(1,yDim); ux] - [ux; zeros(1,yDim)])); % .*step????
%     psi_y = psi_y -   ((alpha_x.*K.*step).*  ([zeros(xDim,1), uy] - [uy, zeros(xDim,1)]));
    psi_x = psi_xOldOld -   dt*alpha_y.*K.* duxdx;
    psi_y = psi_yOldOld -   dt*alpha_x.*K.* duydy;
    psi_xy = psi_xyOldOld + dt*((alpha_x.*alpha_y).*pOld ) ;
    
    % source
    pSource = 10*exp(-.5 * ((n-t0)/width).^2);
    pSource = 10*sin(2*pi*(n/(10*width)));
    p(ceil(xDim/2),ceil(yDim/5)) = p(ceil(xDim/2),ceil(yDim/5)) + pSource;%cos(2*pi*2720*n); p(ceil(xDim/2),ceil(yDim/4))???????

%     duxdx = (1/dx)*([-ux(1,:); ux(1:end-1,:) - ux(2:end,:); ux(end,:)]);
%     duydy = (1/dx)*([-uy(:,1), uy(:,1:end-1) - uy(:,2:end), uy(:,end)]);    
%            
    pOldOld = pOld;
    pOld = p;
    uxOldOld = uxOld;
    uxOld = ux;
    uyOldOld = uyOld;
    uyOld = uy;
    
    psi_xOldOld = psi_xOld;
    psi_xOld = psi_x;
    psi_yOldOld = psi_yOld;
    psi_yOld = psi_y;
    psi_xyOldOld = psi_xyOld;
    psi_xyOld = psi_xy;
    
    
    %ploting
    
    figure(2)
    %surf(p.')
    imagesc(p.')
    title(sprintf('FDTD Time = %.2f msec',n*dt*1e3))
    colorbar
    caxis([-0.5 0.5])
    axis equal
    axis tight
    drawnow
    
end



