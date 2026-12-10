
function [phaseMask,transmissionMask,pillarMask,xMask,yMask,phaseList,radList,phase_target,transList] = pillarMask(maskRadius,OAMs,FL,numPoints,theta)
% PILLARMASK Gives the phase- and transmission profile of the metasurface
% at points determined by xMask and yMask
%
% Data of the nanopillars are given by pillarData.mat. Data includes the
% phases and transmissions of the metasurface for given pillar radius.
% Period of 700nm determines the resolution
%
% maskRadius determines the size of the phasemask, typical size is some
% tens of microns. Number of points is given by maskRadius/period
%
% l0 is an integer value determining the topological charge. This value is
% an integer, and can be also negative
%
% numPoints defines the number of discretized phase values. If no specified
% value is given, the default value is 8

if (nargin < 5)
    theta = 0;
elseif (nargin < 4)
    numPoints = 8;
end
   periodFac = 2;
load('cleanData.mat','period','phase','Transm','radius','wavelength')
np = round(maskRadius/(periodFac*period));
xMask = periodFac*period*(-np:np);
yMask = periodFac*period*(-np:np);

[X,Y] = meshgrid(xMask,yMask);

Efield = 0;

diffractionAngles = linspace(0,2*pi - 2*pi/length(OAMs),length(OAMs));
for el=1:size(OAMs,2)
    if size(OAMs,1) == 2
        weight = OAMs(2,el);

    else
        weight = 1;
    end
    diffr = diffractionAngles(el);
    phaseOAM = -OAMs(1,el)*atan2(Y,X);
    phaseDeflect = -2*pi/wavelength*(X*cos(diffr) + Y*sin(diffr))*sind(theta);
    Efield = Efield + weight*exp(1i*mod(phaseOAM + phaseDeflect,2*pi));
end
phase_target_OAM = -mod(angle(Efield),2*pi);

phase_target_lens = -mod((2*pi/wavelength)*(sqrt(X.^2+Y.^2+FL^2)-FL),2*pi);
%phase_target_lens = -mod(pi*(X.^2+Y.^2)/(wavelength*FL),2*pi);
phase_target = mod(phase_target_OAM + phase_target_lens,2*pi);



phaseMask = 0*phase_target;
pillarMask = 0*phase_target;
transmissionMask = 0*phase_target;

% Limit the number of phase values used, find the corresponding
% transmission for that phase value (defined by the nanopillar)
phaseList = linspace(0,2*pi,numPoints+1);
radList = 0*phaseList;
transList = 0*phaseList;
for i = 1:length(phaseList)
    phaseCheck =  phaseList(i);
    [~,ind] = min(abs(phaseCheck - phase));
    radList(i) = radius(ind);
    transList(i) = Transm(ind);
    
end
transList(end) = transList(1);
radList(end) = radList(1);

% Insert the phases to the phase mask and the corresponding transmission
% values for that phase change
for yInd = 1:size(phase_target,1)
    for xInd = 1:size(phase_target,2)
        phaseVal = phase_target(yInd,xInd);
        [~,ind] = min(abs(phaseVal-phaseList));
        phaseMask(yInd,xInd) = mod(phaseList(ind),2*pi);
        pillarMask(yInd,xInd) = radList(ind);
        transmissionMask(yInd,xInd) = transList(ind);
    end
end
